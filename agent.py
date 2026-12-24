from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from ddgs import DDGS


@tool("Web Search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Returns titles, links and snippets."""
    try:
        results = DDGS().text(query, max_results=6)
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return "No results found."
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body']}"
        for r in results
    )


def run_research(topic: str, groq_api_key: str) -> str:
    llm = LLM(
        model="groq/openai/gpt-oss-120b",
        api_key=groq_api_key,
        temperature=0.3,
        max_tokens=4000,
    )

    researcher = Agent(
        role="Senior Research Analyst",
        goal="Research a topic thoroughly and write an accurate, well-structured report.",
        backstory=(
            "You are a careful analyst. You search the web, compare sources, "
            "and never invent facts. You always cite the URLs you used."
        ),
        tools=[web_search],
        llm=llm,
        max_iter=8,
        verbose=False,
    )

    task = Task(
        description=(
            "Research the topic: {topic}\n"
            "Run several searches from different angles. "
            "Then write a report in Markdown."
        ),
        expected_output=(
            "A Markdown report with: Title, Executive Summary, Key Findings "
            "(bullets), Detailed Analysis, Conclusion, and a Sources list with URLs."
        ),
        agent=researcher,
    )

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )
    result = crew.kickoff(inputs={"topic": topic})
    return result.raw
