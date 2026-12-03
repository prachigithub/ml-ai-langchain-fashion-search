# Semantic Spotter — Generative Fashion Search with LangChain

Semantic Spotter is a natural-language fashion search system that retrieves relevant clothing products from the Myntra catalogue. This project migrates the original LlamaIndex implementation to LangChain while preserving its tool-based retrieval, clothing-query validation, image-rich search results and interactive feedback loop.

## Features

- Semantic search across product descriptions, colours, styles, fabric, patterns and other catalogue attributes.
- LLM-based clothing-query validation and context-aware query refinement.
- Explicit single-colour, single-brand and INR price filters extracted from natural-language requests. Style, occasion, fabric and other attributes are matched semantically, not guaranteed exact filters.
- A LangChain tool-calling agent with an extensible top-20 retrieval tool.
- Direct vector-search fallback if the agent returns no product artifacts or reaches its step limit.
- Scored product results displaying brand, product ID, image, price, rating and description, based on retrieved catalogue records.
- Interactive search refinement using previous effective search constraints.

## Architecture

```mermaid
flowchart TD
    A["Myntra CSV and local images"] --> B["Clean and parse product attributes"]
    B --> C["LangChain Documents"]
    C --> D["OpenAI embeddings"]
    D --> E["InMemoryVectorStore"]
    U["User query"] --> V{"LLM: clothing-related?"}
    V -->|No| U
    V -->|Yes| F["Interpret query and filters"]
    F --> G["LangChain tool-calling agent"]
    G --> H["fashionEngine_Top20 tool"]
    H --> E
    E --> I["Structured product records and scores"]
    G -->|No artifacts / step limit| J["Direct vector search"]
    J --> E
    I --> K["Product table with images"]
    K --> L{"Refine search?"}
    L -->|Yes| U
    L -->|No| M["End"]
```

### Why LangChain?

LangChain provides composable document, model, embedding, vector-store and tool interfaces. The `create_agent` API supplies a tool-calling loop built on LangGraph, and the `content_and_artifact` tool response format separates model-facing search context from the exact catalogue records used by the UI. This design makes it possible to add more retrieval tools in future without changing the interactive search interface.

| Original LlamaIndex implementation | LangChain implementation |
| --- | --- |
| `Document(text, metadata)` | `Document(page_content, metadata)` |
| `OpenAIEmbedding` | `OpenAIEmbeddings` |
| `VectorStoreIndex` | `InMemoryVectorStore` |
| `as_query_engine(similarity_top_k=20)` | `similarity_search_with_score(k=20)` |
| `QueryEngineTool` | `@tool` |
| `ReActAgent.from_tools()` | `create_agent()` |
| `agent.chat()` | `agent.invoke()` |
| `agentResponse.sources` | `ToolMessage.artifact` |
| Free-text yes/no classification | Structured `SearchIntent` |
| `initiateSearch(userinput)` | Same public notebook interface |

This is an agentic retrieval application using one catalogue tool. It is not a multi-agent or MCP application; the architecture permits adding more tools later.

## Dataset

Source: [Myntra Fashion Product Dataset (Kaggle)](https://www.kaggle.com/datasets/djagatiya/myntra-fashion-product-dataset).

Use the original notebook's directory structure:

```text
Data/
├── FashionDataset/
│   └── FashionDatasetv2.csv
└── images/
    ├── <p_id>.jpg
    └── ...
```

If your downloaded archive uses other filenames, set `FASHION_CSV` and `FASHION_IMAGES` in `.env` or move the files. Images must be named by product ID. Missing images are shown as unavailable. The dataset and images are not included in this repository.

Expected CSV columns: `p_id`, `description`, `p_attributes`, `colour`, `brand`, `ratingCount`, `price`, `products`, `avg_rating`. The original notebook also contained other optional columns. Product prices are treated as INR.

## Setup

Use Python 3.11 or 3.12 and an OpenAI API key with access to the configured chat and embedding models.

```bash
git clone https://github.com/prachigithub/Semantic_Spotter.git
cd Semantic_Spotter
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

The clone URL is the original project repository; these commands assume you have uploaded the migrated files there (or use the URL of your new LangChain repository instead). Alternatively, extract the project ZIP and run the setup commands in its directory.

On Windows PowerShell use `.venv\\Scripts\\Activate.ps1` and `Copy-Item .env.example .env`.

Edit `.env` to set `OPENAI_API_KEY`. Do not commit it. Default models: `gpt-4o-mini` and `text-embedding-3-small`; these can be changed in `.env` to models available to your account.

Place the downloaded data in the directory above, then start Jupyter:

```bash
jupyter lab
```

Open `Semantic_Spotter_LangChain.ipynb` and run the cells in order. Indexing runs in memory and sends product text to the embedding API; the LLM receives queries and retrieved product context. Each index rebuild and search can incur API charges.

## Usage

After running the setup cells, uncomment an example or create a new notebook cell:

```python
userinput = "Blue Tshirts"
initiateSearch(userinput)
```

Other queries:

```python
initiateSearch("flower printed shirt")
initiateSearch("Blue jeans under 1500 rupees")
initiateSearch("I want to buy medicines")
```

The last query should trigger a prompt for a clothing-related search. After viewing the results, answer `yes` to refine (e.g. `only cotton`) or `no` to finish. A refinement uses the previous effective search and constraints, rather than relying on model memory across independent agent invocations.

## Migration changes and limitations

- Robust attribute parsing uses JSON and `ast.literal_eval` rather than global quote replacement.
- Products with optional missing values are retained; duplicate or invalid product IDs/descriptions are removed. This differs from the original all-column `dropna()` cleaning, so indexed counts can differ.
- Explicit catalogue metadata is included in the embedded text for semantic matching. Numeric filters enforce parsed price bounds; the LLM's interpretation of user constraints can still be imperfect.
- Product results are grounded in tool artifacts. Multiple calls are deduplicated and ranked by their highest cosine similarity; scores from different rewritten queries are only approximate comparisons.
- Direct fallback returns all matching products instead of returning inside the original result-building loop, and the correct fallback results are displayed.
- No recursive retry calls; a new search starts with no previous context. A refinement can replace existing constraints.
- No hard relevance threshold, so semantic results may be approximate. Exact style/occasion/fabric matching and production-scale persistent indexing are future enhancements.
- The original local API key text file has been replaced by environment configuration.

## Validation

The notebook structure and Python syntax were checked. Synthetic smoke checks using test doubles verified attribute parsing, catalogue cleaning, strict price filtering, result deduplication, table formatting and invalid-query/refinement flow. The actual LangChain/OpenAI agent and embedding pipeline have not been executed here because the dataset, API credentials and LangChain dependencies are not available in the validation environment. Run the notebook locally for full end-to-end verification.

## References

- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain in-memory vector store](https://reference.langchain.com/python/langchain-core/vectorstores/in_memory/InMemoryVectorStore)
- [Myntra dataset](https://www.kaggle.com/datasets/djagatiya/myntra-fashion-product-dataset)
