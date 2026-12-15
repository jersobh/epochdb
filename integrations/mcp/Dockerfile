FROM python:3.11-slim

WORKDIR /app

# Install epochdb with MCP + local embedding & extraction support
RUN pip install --no-cache-dir "epochdb[mcp,embeddings,extraction]"

# Default persistent volume for EpochDB hot/cold tiers and WAL
ENV EPOCHDB_STORAGE_DIR=/data/epochdb
ENV EMBEDDING_MODEL=jersobh/epochdb-embed
ENV EMBEDDING_DIM=384
ENV EPOCHDB_EXTRACTION_MODEL=jersobh/epochdb-extractor
VOLUME ["/data/epochdb"]

ENTRYPOINT ["epochdb-mcp"]
