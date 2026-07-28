import os

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


class WebSearcher:
    """
    Searches trusted medical websites when the uploaded
    documents do not contain the required information.
    """

    TRUSTED_DOMAINS = [
        "who.int",
        "nih.gov",
        "ncbi.nlm.nih.gov",
        "cdc.gov",
        "mayoclinic.org",
        "nhs.uk",
        "heart.org",
        "medlineplus.gov",
    ]

    def __init__(self):

        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise ValueError(
                "TAVILY_API_KEY not found in .env"
            )

        self.client = TavilyClient(api_key=api_key)

    ###############################################################

    def search(self, question):

        try:

            response = self.client.search(
                query=question,
                search_depth="advanced",
                topic="general",
                max_results=5,
                include_answer=True,
                include_raw_content=False,
                include_images=False,
                include_domains=self.TRUSTED_DOMAINS,
            )

        except Exception as e:

            return {
                "answer": f"Web search failed.\n\n{e}",
                "confidence": 0.0,
                "source_type": "web",
                "sources": [],
            }

        ###########################################################

        answer = response.get(
            "answer",
            "No answer found."
        )

        sources = []

        for result in response.get("results", []):

            sources.append(
                {
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content": result.get("content", ""),
                }
            )

        confidence = min(
            1.0,
            len(sources) / 5
        )

        return {
            "answer": answer,
            "confidence": confidence,
            "source_type": "web",
            "sources": sources,
        }
