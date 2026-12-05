import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from anthropic import Anthropic


def get_stock_news(stock_query: str, limit: int = 8) -> list[dict]:
    """Google News RSS se stock ki latest headlines aur timestamps fetch karta hai."""
    encoded_q = urllib.parse.quote(f"{stock_query} stock")
    url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en"

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        xml_data = resp.read()

    root = ET.fromstring(xml_data)
    headlines = []
    for item in root.findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source = (item.findtext("source") or "").strip()
        link = (item.findtext("link") or "").strip()
        if title:
            headlines.append(
                {
                    "title": title,
                    "published_at": pub_date,
                    "source": source,
                    "url": link,
                }
            )
    return headlines


def analyze_stock_outcomes_with_claude(
    stock_name: str,
    symbol: str,
    timeframe_horizon: str = "1 to 4 weeks",
    extra_requirements: str = "",
    model: str | None = None,
) -> dict:
    """Stock news ko Claude API ke zariye analyze karke all possible outcomes nikalta hai."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable set karein.")

    model_name = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    news_data = get_stock_news(stock_name, limit=8)

    client = Anthropic(api_key=api_key)

    system_prompt = (
        "You are an equity scenario and news analyst. "
        "Base your analysis strictly on the provided stock news items and user requirements. "
        "Do not invent guaranteed predictions or future prices. "
        "Generate all plausible outcomes (Bullish, Base/Neutral, Bearish, and Tail/Event Risk) "
        "with probabilities summing to 100, catalysts/triggers, invalidation/risks, and watch items. "
        "Return strictly valid JSON."
    )

    user_input = {
        "stock_name": stock_name,
        "symbol": symbol,
        "horizon": timeframe_horizon,
        "user_requirements": extra_requirements or "Standard multi-scenario news breakdown.",
        "news_headlines": news_data,
        "output_schema": {
            "stock": "string",
            "symbol": "string",
            "horizon": "string",
            "news_summary": "string",
            "key_catalysts": ["string"],
            "all_possible_outcomes": [
                {
                    "scenario": "Bullish | Base/Neutral | Bearish | Tail Risk",
                    "probability_pct": "number",
                    "indicative_price_zone": "string",
                    "rationale": "string",
                    "confirming_triggers": ["string"],
                    "invalidation_or_risks": ["string"],
                }
            ],
            "monitoring_checklist": ["string"],
            "disclaimer": "Educational scenario analysis only, not investment advice.",
        },
    }

    response = client.messages.create(
        model=model_name,
        max_tokens=1800,
        temperature=0.2,
        system=system_prompt,
        messages=[
            {
                "role": "user",
                "content": json.dumps(user_input, ensure_ascii=False, indent=2),
            }
        ],
    )

    raw_output = "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ).strip()

    if raw_output.startswith("```"):
        lines = raw_output.splitlines()
        raw_output = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()

    return json.loads(raw_output)


def show_results(report: dict) -> None:
    print(
        f"\n=== {report.get('stock')} ({report.get('symbol')}) | Horizon: {report.get('horizon')} ==="
    )
    print(f"News Summary: {report.get('news_summary')}\n")

    print("Key Catalysts:")
    for c in report.get("key_catalysts", []):
        print(f"  - {c}")

    print("\nAll Possible Outcomes:")
    for i, item in enumerate(report.get("all_possible_outcomes", []), start=1):
        print(
            f"\n{i}. {item.get('scenario')} — {item.get('probability_pct')}% | Zone: {item.get('indicative_price_zone')}"
        )
        print(f"   Rationale: {item.get('rationale')}")
        if item.get("confirming_triggers"):
            print(f"   Triggers: {', '.join(item['confirming_triggers'])}")
        if item.get("invalidation_or_risks"):
            print(f"   Invalidation / Risks: {', '.join(item['invalidation_or_risks'])}")

    if report.get("monitoring_checklist"):
        print("\nMonitoring Checklist:")
        for m in report["monitoring_checklist"]:
            print(f"  - {m}")

    print(f"\nDisclaimer: {report.get('disclaimer', '')}\n")


if __name__ == "__main__":
    # Apni zaroorat ke hisaab se yahan stock, timeframe, aur requirements badlein:
    result = analyze_stock_outcomes_with_claude(
        stock_name="Reliance Industries",
        symbol="RELIANCE.NS",
        timeframe_horizon="1 to 4 weeks",
        extra_requirements="Focus on retail/telecom/O2C news, earnings triggers, and strict risk invalidation.",
    )
    show_results(result)
