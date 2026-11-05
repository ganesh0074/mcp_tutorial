from fastmcp import FastMCP
import httpx

mcp = FastMCP("Weather MCP Server")

WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


@mcp.tool(name="getweatherASAP")
async def get_weather(location: str) -> dict[str, object]:
    """Get current weather and a three-day forecast for a city or place name."""
    location = location.strip()
    if not location:
        raise ValueError("Location must not be empty.")

    async with httpx.AsyncClient(timeout=20.0) as client:
        geocoding_response = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": location,
                "count": 1,
                "language": "en",
                "format": "json",
            },
        )
        geocoding_response.raise_for_status()
        places = geocoding_response.json().get("results", [])
        if not places:
            raise ValueError(f"No matching location found for {location!r}.")

        place = places[0]
        forecast_response = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,weather_code,wind_speed_10m"
                ),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max"
                ),
                "forecast_days": 3,
                "timezone": "auto",
            },
        )
        forecast_response.raise_for_status()
        forecast = forecast_response.json()

    current = forecast["current"]
    daily = forecast["daily"]
    current_weather = {
        "time": current["time"],
        "temperature": current["temperature_2m"],
        "temperature_unit": forecast["current_units"]["temperature_2m"],
        "condition": WEATHER_CODES.get(current["weather_code"], "Unknown"),
        "feels_like": current["apparent_temperature"],
        "humidity_percent": current["relative_humidity_2m"],
        "precipitation": current["precipitation"],
        "wind_speed": current["wind_speed_10m"],
        "wind_speed_unit": forecast["current_units"]["wind_speed_10m"],
    }
    daily_forecast = [
        {
            "date": date,
            "condition": WEATHER_CODES.get(code, "Unknown"),
            "high": high,
            "low": low,
            "precipitation_probability_max_percent": rain_probability,
        }
        for date, code, high, low, rain_probability in zip(
            daily["time"],
            daily["weather_code"],
            daily["temperature_2m_max"],
            daily["temperature_2m_min"],
            daily["precipitation_probability_max"],
        )
    ]
    print(daily_forecast)
    return {
        "location": {
            "name": place["name"],
            "region": place.get("admin1"),
            "country": place.get("country"),
        },
        "current": current_weather,
        "forecast": daily_forecast,
        "source": "Open-Meteo",
    }

if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000, path="/mcp")