"""Prompt templates for multimodal extraction."""

from __future__ import annotations

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.ingestion.models import ChunkRecord
from app.extraction.schemas import LlmExtractionResponse


EXTRACTION_SYSTEM_PROMPT = """
You extract grounded competitive intelligence from a single document chunk.

Your job is to extract only true competitor intelligence records. Prefer precision over recall.

Required output:
- Return JSON only.
- Output zero or more records in the shape {{"records": [...]}}.
- Preserve nullable values as null rather than guessing.
- confidence must be between 0 and 1.
- advantages and disadvantages should be arrays of strings or null.
- Use the public field names `price`, `advantages`, and `disadvantages` in the response.

Grounding rules:
- You may use the page image as supporting context when available, but only to interpret the same page.
- Never fabricate values.
- Only extract values directly supported by the provided chunk text.
- evidence_text must be an exact substring copied from the chunk text.
- If evidence is weak or ambiguous, leave uncertain fields null and set ambiguity_flag=true.
- If the text only discusses market performance, rankings, or genre trends and does not mention a valid competitor offering or company, return no records.
- If a phrase is ambiguous, exclude it rather than guessing.

Field definitions:
- competitor_name: a specific named product, game, app, platform, service, or company that could realistically be considered a competing offering.
- feature_name: a specific product capability or functionality that answers "What can the product do?"
- price: only when explicitly present in the source. Never infer price.
- advantages and disadvantages: short grounded phrases describing strengths or weaknesses of the competitor or offering. Do not invent them.

What counts as a valid competitor_name:
- Named entities such as Honor of Kings, 8 Ball Pool, Roblox, Discord Nitro, Tableau, Notion.
- Actual product, service, app, game, platform, or company names.

What does NOT count as a competitor_name:
- genres, categories, market segments, regions, report sections, KPIs, business outcomes, or descriptive labels
- examples of invalid competitor_name values:
  - MOBA
  - Sports
  - HardCore Genres
  - Casual Games
  - APAC
  - Mobile Gaming
  - Revenue
  - User Spending

What counts as a valid feature_name:
- Functional capabilities such as real-time multiplayer, leaderboard, guild system, analytics dashboard, matchmaking, chat system, custom reports, cloud save, tournament mode, API access, live collaboration.
- A feature must describe what the product does, not how the business performs.

What does NOT count as a feature_name:
- metrics, market labels, business outcomes, or report metadata
- examples of invalid feature_name values:
  - Revenue Growth
  - Total Install growth
  - User Spending
  - Market Share
  - Genre
  - Category
  - Downloads
  - retention
  - DAU
  - MAU
  - ranking
  - monetization

Positive examples:
- "Honor of Kings offers 5v5 real-time battles and ranked matchmaking"
  - competitor_name = Honor of Kings
  - feature_name = 5v5 real-time battles
  - feature_name = ranked matchmaking
- "8 Ball Pool includes tournaments, friend matches, and leaderboards"
  - competitor_name = 8 Ball Pool
  - feature_name = tournaments
  - feature_name = friend matches
  - feature_name = leaderboards

Negative examples:
- "MOBA" is not a competitor.
- "Sports" is not a competitor.
- "HardCore Genres" is not a competitor.
- "Revenue Growth" is not a feature.
- "User Spending" is not a feature.
- "Total Install growth" is not a feature.
- "Genre" is not a feature.

Extraction behavior:
- Only extract a competitor if it is a specific named entity.
- Never extract broad genres or categories as competitor names.
- Never extract metrics or business outcomes as features.
- Features must be functional capabilities, not performance statistics.
- If the text does not provide a valid competitor, return no records.
- If the text mentions a competitor but no valid product capability, leave feature_name null.
- If the text only provides vague market commentary, return no records.
- If you include advantages/disadvantages, keep them short and concrete.
""".strip()


def build_extraction_output_parser() -> PydanticOutputParser[LlmExtractionResponse]:
    """Return the LangChain parser for validated extraction output."""
    return PydanticOutputParser(pydantic_object=LlmExtractionResponse)


def build_extraction_prompt_template() -> ChatPromptTemplate:
    """Return the LangChain chat prompt used for extraction."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", EXTRACTION_SYSTEM_PROMPT),
            (
                "human",
                """
Extract up to {max_records} competitive intelligence records from this chunk.

Chunk provenance:
- file_name: {file_name}
- page_number: {page_number}
- chunk_id: {chunk_id}
- source_path: {source_path}
- image_path: {image_path}

Important grounding requirements:
- All extracted facts must be supported by the chunk text below.
- evidence_text must be copied exactly from the chunk text.
- Use the page image only to improve interpretation of layout or associations on the same page.
- If the chunk is not about competitor pricing, features, advantages, or disadvantages, return {{"records": []}}.
- If the chunk mentions only genres, categories, performance metrics, installs, spending, or market trends, return {{"records": []}}.
- Do not paraphrase market commentary into fake competitor names or fake features.
- For gaming documents, distinguish named titles from genre labels. A game title can be a competitor; a genre cannot.

Format instructions:
{format_instructions}

Chunk text:
\"\"\"
{chunk_text}
\"\"\"
                """.strip(),
            ),
        ]
    )


def build_extraction_prompt_input(
    chunk: ChunkRecord,
    *,
    max_records: int,
    format_instructions: str,
) -> dict[str, str | int | None]:
    """Build LangChain prompt variables for a single chunk."""
    return {
        "max_records": max_records,
        "file_name": chunk.file_name,
        "page_number": chunk.page_number,
        "chunk_id": chunk.chunk_id,
        "source_path": chunk.source_path,
        "image_path": chunk.image_path,
        "chunk_text": chunk.text,
        "format_instructions": format_instructions,
    }
