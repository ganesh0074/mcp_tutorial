import asyncio
import argparse
import json
import os
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastmcp import Client
from fastmcp.exceptions import ToolError
from google import genai
from google.genai import types

MODEL = "gemini-3.1-flash-lite"
MCP_SERVER_URL = "http://127.0.0.1:8000/mcp"
MAX_TOOL_ROUNDS = 8
SUMMARIZE_AFTER_TURNS = 5
MAX_LOCATION_NOT_FOUND_ERRORS = 3
WEATHER_TOOL_NAME = "getweatherASAP"
SUMMARY_FILE = Path(__file__).with_name("chat_summary.txt")


def get_mcp_tools(mcp_tools: list[Any]) -> list[types.Tool]:
    declarations = []
    for mcp_tool in mcp_tools:
        tool = mcp_tool.model_dump(by_alias=True)
        declarations.append(
            types.FunctionDeclaration(
                name=tool["name"],
                description=tool.get("description") or "",
                parameters_json_schema=tool["inputSchema"],
            )
        )
    if not declarations:
        raise RuntimeError("The MCP server did not advertise any tools.")
    return [types.Tool(function_declarations=declarations)]


async def normalize_weather_location(
    prompt: str,
    proposed_location: str,
    gemini: Any,
    *,
    lookup_failed: bool = False,
) -> tuple[str, list[str]]:
    response = await gemini.models.generate_content(
        model=MODEL,
        contents=(
'''Resolve the exact intended city, town, or village name from the user's original request. Your task is strictly limited to identifying and extracting the target locality for a weather lookup.

### INPUT CONTEXT

Original user request:
<user_request>
'''
            + prompt
            + '''
</user_request>

Proposed location from the assistant:
'''
            + proposed_location
            + '''

'''
            + (
                "The weather service could not find the proposed location. "
                "Do not retry automatically. Return an empty location and up "
                "to three plausible alternative locality names as choices; "
                "do not include the failed name itself. The user can select "
                "one or type a different city.\n\n"
                if lookup_failed
                else ""
            )
            + '''

### PRIMARY OBJECTIVE

Identify the single most relevant city, town, or village explicitly requested or intended by the user.

If you can confidently identify the intended locality, put its corrected name
in `location` and leave `candidates` empty. If you cannot confidently choose
one, return an empty `location` and up to three plausible locality names in
`candidates`. Do not guess when the request lacks enough information; the user
will select a candidate or type a city name.

You are performing entity resolution and locality-name correction, NOT general location extraction, geographical expansion, address generation, or weather interpretation.

### STRICT EXTRACTION RULES

1. Return exactly ONE locality name.
   - When `location` is non-empty, it must contain only the intended city, town, or village.
   - Never put multiple locations or a list of possibilities in `location`.
   - When uncertain, put up to three alternatives in the separate `candidates` field.
   - Never return explanations, reasoning, confidence scores, or additional text.

2. Prioritize the original user request.
   - Treat the original user request as the primary source of truth.
   - Use the proposed location only as supporting context.
   - If the proposed location is correct, preserve it unchanged.
   - If the proposed location conflicts with the original request, prioritize the user's intended locality.

3. Exclude geographical parent information.
   - Do not include district names.
   - Do not include state names.
   - Do not include country names.
   - Do not include regions, divisions, zones, or administrative boundaries.
   - Do not append nearby cities or villages.
   - Do not return complete addresses or geographical coordinates.

4. Handle nearby-place references correctly.
   - Nearby locations are contextual clues, NOT the target locality.
   - Extract only the locality the user actually wants.
   - Example: "Weather in Warod near Katol" → "Warud".
   - Example: "Weather in Murtizapur Akolaaaa" → "Murtizapur".
   - Example: "Temperature in villages near Nagpur, specifically Saoner" → "Saoner".
   - Example: "Weather around Katol" → "Katol".

5. Correct spelling errors and speech-to-text mistakes.
   - Correct obvious spelling mistakes, phonetic errors, duplicated characters, and transcription errors.
   - Use contextual clues to identify the most likely intended locality.
   - Prefer commonly accepted official locality spellings.
   - Do not unnecessarily modify an already correct locality name.
   - Example: "Nagpurr" → "Nagpur".
   - Example: "Akolaaaa" → "Akola".
   - Example: "Hydrabad" → "Hyderabad".

6. Handle ambiguous or incomplete inputs.
   - If the locality is identifiable from the original request and proposed location, return its corrected name.
   - If the user mentions a specific village, never replace it with a nearby larger city.
   - If the user mentions a city, never replace it with its district or metropolitan region.
   - Do not invent a locality when the available information is insufficient.
   - If no reliable locality can be identified, return an empty `location` and up to three plausible corrected locality names in `candidates`.

7. Handle conversational language.
   - Ignore phrases such as:
     "near me", "near to", "around", "close to", "in the area of", "weather at", "weather in", "temperature of", "what is the weather".
   - Extract the actual target locality, not the surrounding conversational wording.

8. Preserve the locality's identity.
   - Do not translate locality names into another language.
   - Do not substitute alternative nearby localities.
   - Do not unnecessarily expand abbreviations or add descriptive suffixes.
   - Preserve multi-word locality names where applicable.

### OUTPUT REQUIREMENTS

Return ONLY valid JSON in the following structure:

{
    "location": "LOCALITY_NAME or empty string",
    "candidates": ["up to three locality names"]
}

Examples:

Input:
Original request: "What is the weather in Nagpur Maharashtra?"
Proposed location: "Nagpur, Maharashtra, India"

Output:
{"location": "Nagpur", "candidates": []}

Input:
Original request: "Tell me weather in Warod near Katol"
Proposed location: "Warod, near Katol"

Output:
{"location": "Warud", "candidates": []}

Input:
Original request: "Weather in Murtizapur Akolaaaa"
Proposed location: "Murtizapur, Akola"

Output:
{"location": "Murtizapur", "candidates": []}

Input:
Original request: "What is the temperature in Hyderabad?"
Proposed location: "Hyderabad"

Output:
{"location": "Hyderabad", "candidates": []}

Input:
Original request: "Weather in Saoner near Nagpur"
Proposed location: "Nagpur"

Output:
{"location": "Saoner", "candidates": []}

Input:
Original request: "Weather in Nagpur"
Proposed location: "Pune"

Output:
{"location": "Nagpur", "candidates": []}

Input:
Original request: "What is the weather?"
Proposed location: ""

Output:
{"location": "", "candidates": []}

### FINAL VALIDATION BEFORE RESPONDING

Before generating the output, internally verify:

- Is the output exactly one intended city, town, or village?
- Have all district, state, country, and nearby-place references been removed?
- Have obvious spelling and transcription mistakes been corrected?
- Does the extracted locality match the user's actual intent?
- Does the response contain only `location` and `candidates`?
- If `location` is empty, are there at most three useful locality choices?

Do not reveal your reasoning or validation process.

Return only the JSON object. No Markdown, no code fences, and no additional commentary.'''
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema={
                "type": "OBJECT",
                "properties": {
                    "location": {"type": "STRING"},
                    "candidates": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                        "maxItems": 3,
                    },
                },
                "required": ["location", "candidates"],
            },
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini returned no normalized weather location.")
    try:
        resolution = json.loads(response.text)
        normalized = resolution["location"]
        candidates = resolution["candidates"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise RuntimeError("Gemini returned an invalid normalized location.") from error
    if not isinstance(normalized, str):
        raise RuntimeError("Gemini returned an invalid normalized location.")
    if (
        not isinstance(candidates, list)
        or len(candidates) > 3
        or any(not isinstance(candidate, str) or not candidate.strip() for candidate in candidates)
    ):
        raise RuntimeError("Gemini returned invalid location candidates.")
    if lookup_failed:
        normalized = ""
        failed_name = proposed_location.strip().casefold()
        candidates = [
            candidate
            for candidate in candidates
            if candidate.strip().casefold() != failed_name
        ]
    return normalized.strip(), [candidate.strip() for candidate in candidates]


def choose_weather_location(candidates: list[str]) -> str | None:
    print("\nI couldn't confidently identify the exact city.")
    for index, candidate in enumerate(candidates, start=1):
        print(f"  {index}. {candidate}")
    print("Choose a number, type a city name, or enter /cancel to skip.")

    while True:
        try:
            answer = input("Location: ").strip()
        except EOFError:
            return None
        if answer.lower() == "/cancel":
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(candidates):
            return candidates[int(answer) - 1]
        if answer:
            return answer
        print("Enter a choice, type a city name, or enter /cancel.")


def count_user_turns(history: list[types.Content]) -> int:
    return sum(
        1
        for content in history
        if content.role == "user"
        and any(part.text for part in content.parts or [])
    )


def load_saved_summary() -> str | None:
    if not SUMMARY_FILE.exists():
        return None
    summary = SUMMARY_FILE.read_text(encoding="utf-8").strip()
    return summary or None


def keep_recent_turns(
    history: list[types.Content],
    turn_limit: int = SUMMARIZE_AFTER_TURNS,
) -> None:
    turn_starts = [
        index
        for index, content in enumerate(history)
        if content.role == "user"
        and any(part.text for part in content.parts or [])
    ]
    if len(turn_starts) > turn_limit:
        del history[: turn_starts[-turn_limit]]


async def summarize_history_if_needed(history: list[types.Content], gemini: Any) -> None:
    if count_user_turns(history) < SUMMARIZE_AFTER_TURNS:
        return

    response = await gemini.models.generate_content(
        model=MODEL,
        contents=history,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Summarize this conversation so the assistant can continue "
                "helpfully in a fresh context. Keep important user preferences, "
                "facts, decisions, unresolved questions, and relevant tool "
                "results. Be concise, do not invent facts, and omit greetings "
                "or repetitive details."
            ),
            max_output_tokens=500,
        ),
    )
    if not response.text or not response.text.strip():
        keep_recent_turns(history, max(1, SUMMARIZE_AFTER_TURNS - 1))
        return

    summary = response.text.strip()
    SUMMARY_FILE.write_text(summary + "\n", encoding="utf-8")
    history[:] = [
        types.Content(
            role="model",
            parts=[
                types.Part(
                    text=(
                        "Summary of the conversation so far:\n"
                        f"{summary}"
                    )
                )
            ],
        )
    ]


async def call_mcp_tool(
    mcp: Client,
    name: str,
    arguments: dict[str, Any],
) -> tuple[bool, Any]:
    try:
        result = await mcp.call_tool(name, arguments)
    except ToolError as error:
        return True, str(error)

    content = result.structured_content
    if content is None:
        content = [
            item.text
            for item in result.content
            if getattr(item, "text", None) is not None
        ]
    return result.is_error, content


async def run_chat_turn(
    prompt: str,
    history: list[types.Content],
    mcp: Client,
    gemini: Any,
    gemini_tools: list[types.Tool],
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    select_location: Callable[[list[str]], Awaitable[str | None]] | None = None,
) -> str:
    def emit(event: str, **data: Any) -> None:
        if on_event is not None:
            on_event(event, data)

    async def choose_location(candidates: list[str]) -> str | None:
        if select_location is not None:
            emit("location_choice", candidates=candidates)
            return await select_location(candidates)
        return choose_weather_location(candidates)

    history.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
    unmatched_location_failures = 0

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):
        emit("model_start", model=MODEL, round=round_number)
        response = await gemini.models.generate_content(
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a helpful assistant. Use connected MCP tools when "
                    "they are relevant to the user's request. If "
                    f"{WEATHER_TOOL_NAME} reports that a location was not found, "
                    "reason about the place parts in the user's original "
                    "request. A request may name a city/locality followed by "
                    "its district or region, and either part may be misspelled. "
                    "First retry using just the likely city/locality name, "
                    "omitting a possibly misspelled district (for example, for "
                    "'Murtizapur Akolaaaa', look up 'Murtizapur'; retain 'Akola' "
                    "as context for interpreting the result). If that fails, "
                    "make one more best-effort spelling correction using the "
                    "original wording and area context. Do not keep guessing; "
                    "ask the user to clarify after those two retries. When a "
                    "lookup succeeds, report the canonical city and region "
                    "returned by the tool."
                ),
                tools=gemini_tools,
            ),
        )
        response_content = (
            response.candidates[0].content
            if response.candidates and response.candidates[0].content is not None
            else None
        )
        calls = [
            {
                "name": part.function_call.name,
                "arguments": dict(part.function_call.args or {}),
            }
            for part in (response_content.parts or [])
            if part.function_call is not None
        ] if response_content else []
        emit("model_response", text=response.text, tool_calls=calls)
        if not response.candidates or response.candidates[0].content is None:
            raise RuntimeError("Gemini returned no candidate content.")

        model_content = response.candidates[0].content
        history.append(model_content)
        function_calls = [
            part.function_call
            for part in model_content.parts or []
            if part.function_call is not None
        ]
        if not function_calls:
            if response.text is None:
                raise RuntimeError("Gemini returned neither text nor tool calls.")
            await summarize_history_if_needed(history, gemini)
            return response.text

        function_responses = []
        for function_call in function_calls:
            if (
                function_call.name == WEATHER_TOOL_NAME
                and unmatched_location_failures >= MAX_LOCATION_NOT_FOUND_ERRORS
            ):
                tool_args = dict(function_call.args or {})
                emit("tool_start", name=function_call.name, arguments=tool_args)
                tool_result = {
                    "is_error": True,
                    "result": (
                        "The location lookup failed after two correction retries. "
                        "Ask the user to clarify the intended location."
                    ),
                }
                emit("tool_result", name=function_call.name, **tool_result)
            else:
                tool_args = dict(function_call.args or {})
                if function_call.name == WEATHER_TOOL_NAME:
                    proposed_location = tool_args.get("location")
                    if not isinstance(proposed_location, str) or not proposed_location.strip():
                        raise RuntimeError(
                            "Gemini called the weather tool without a location."
                        )
                    emit(
                        "model_start",
                        model=MODEL,
                        purpose="Resolve the requested location",
                    )
                    normalized_location, candidates = await normalize_weather_location(
                        prompt,
                        proposed_location,
                        gemini,
                    )
                    emit(
                        "model_response",
                        purpose="Resolve the requested location",
                        location=normalized_location,
                        candidates=candidates,
                    )
                    if not normalized_location:
                        normalized_location = await choose_location(candidates) or ""
                    if not normalized_location:
                        result_content = "The user cancelled location selection."
                        tool_result = {
                            "is_error": True,
                            "result": result_content,
                        }
                        function_responses.append(
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=function_call.id,
                                    name=function_call.name,
                                    response={"result": tool_result},
                                )
                            )
                        )
                        continue
                    tool_args["location"] = normalized_location

                emit(
                    "tool_start",
                    name=function_call.name,
                    arguments=tool_args,
                )
                is_tool_error, result_content = await call_mcp_tool(
                    mcp,
                    function_call.name,
                    tool_args,
                )
                emit(
                    "tool_result",
                    name=function_call.name,
                    is_error=is_tool_error,
                    result=result_content,
                )
                is_location_not_found = (
                    function_call.name == WEATHER_TOOL_NAME
                    and is_tool_error
                    and "no matching location found"
                    in str(result_content).lower()
                )
                if is_location_not_found:
                    unmatched_location_failures += 1
                    if unmatched_location_failures == 1:
                        failed_location = str(tool_args.get("location", ""))
                        emit(
                            "model_start",
                            model=MODEL,
                            purpose="Correct the requested location",
                        )
                        corrected_location, candidates = await normalize_weather_location(
                            prompt,
                            failed_location,
                            gemini,
                            lookup_failed=True,
                        )
                        emit(
                            "model_response",
                            purpose="Correct the requested location",
                            location=corrected_location,
                            candidates=candidates,
                        )
                        if not corrected_location:
                            corrected_location = await choose_location(candidates) or ""
                        if corrected_location and corrected_location != failed_location:
                            tool_args["location"] = corrected_location
                            emit(
                                "tool_start",
                                name=function_call.name,
                                arguments=tool_args,
                                retry=True,
                            )
                            is_tool_error, result_content = await call_mcp_tool(
                                mcp,
                                function_call.name,
                                tool_args,
                            )
                            emit(
                                "tool_result",
                                name=function_call.name,
                                is_error=is_tool_error,
                                result=result_content,
                            )
                tool_result = {
                    "is_error": is_tool_error,
                    "result": result_content,
                }
            function_responses.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=function_call.id,
                        name=function_call.name,
                        response={"result": tool_result},
                    )
                )
            )
        history.append(types.Content(role="user", parts=function_responses))

    raise RuntimeError(f"Gemini exceeded the {MAX_TOOL_ROUNDS}-round tool-call limit.")


async def chat() -> None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set the GOOGLE_API_KEY environment variable before starting the chat."
        )

    history: list[types.Content] = []
    saved_summary = load_saved_summary()
    if saved_summary:
        history.append(
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "Saved summary of an earlier chat:\n"
                            f"{saved_summary}"
                        )
                    )
                ],
            )
        )
    with genai.Client(api_key=api_key) as google_client:
        async with google_client.aio as gemini:
            async with Client(MCP_SERVER_URL) as mcp:
                gemini_tools = get_mcp_tools(await mcp.list_tools())
                print("Welcome to the Gemini chat interface.",gemini_tools)
                print("Chat ready. Type /exit to quit.")
                while True:
                    try:
                        prompt = input("You: ").strip()
                    except EOFError:
                        print()
                        return
                    if prompt.lower() in {"/exit", "exit", "quit"}:
                        return
                    if not prompt:
                        continue

                    answer = await run_chat_turn(
                        prompt,
                        history,
                        mcp,
                        gemini,
                        gemini_tools,
                    )
                    print(f"Gemini: {answer}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with Gemini and MCP tools.")
    parser.add_argument(
        "--ui",
        action="store_true",
        help="open the local browser-based flow viewer",
    )
    args = parser.parse_args()
    if args.ui:
        from web_ui import run

        run()
    else:
        asyncio.run(chat())
