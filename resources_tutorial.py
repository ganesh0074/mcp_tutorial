"""A small, runnable introduction to FastMCP resources.

Run an in-process lesson:
    .\\.venv\\Scripts\\python.exe resources_tutorial.py

Run this server for an MCP client:
    .\\.venv\\Scripts\\python.exe resources_tutorial.py --serve
"""

import argparse
import asyncio
import json

from fastmcp import Client, FastMCP

mcp = FastMCP("Resources Tutorial")


@mcp.resource("library://welcome", mime_type="text/markdown")
def welcome_note() -> str:
    """A fixed resource URI that returns a short welcome note."""
    return "# Welcome\n\nThis text is available at `library://welcome`."


@mcp.resource("books://{title}", mime_type="application/json")
def book_details(title: str) -> dict[str, str]:
    """A resource template: the requested URI supplies the book title."""
    return {
        "title": title,
        "summary": f"This is a sample description for {title}.",
    }


async def run_lesson() -> None:
    """Connect an in-process client and read the resources like an MCP client."""
    async with Client(mcp) as client:
        resources = await client.list_resources()
        print("1. Resources advertised by the server:")
        for resource in resources:
            print(f"   {resource.uri} ({resource.mime_type})")

        templates = await client.list_resource_templates()
        print("\nResource templates:")
        for template in templates:
            print(f"   {template.uri_template} ({template.mime_type})")

        print("\n2. Read the fixed resource:")
        for content in await client.read_resource("library://welcome"):
            print(content.text)

        print("\n3. Read the template for a particular book:")
        uri = "books://The%20Hobbit"
        for content in await client.read_resource(uri):
            print(json.dumps(json.loads(content.text), indent=2))

        print(
            "\nNotice: the template is defined once, but its URI parameter "
            "changes the returned content."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serve",
        action="store_true",
        help="serve the example over HTTP at http://127.0.0.1:8001/mcp",
    )
    args = parser.parse_args()

    if args.serve:
        mcp.run(transport="http", host="127.0.0.1", port=8001, path="/mcp")
    else:
        asyncio.run(run_lesson())


if __name__ == "__main__":
    main()
