try:
        emb_resp = openai.Embedding.create(model="text-embedding-3-small", input=chunks)
        embeddings = [d["embedding"] for d in emb_resp["data"]]
        logger.info("Created %d embeddings", len(embeddings))
    except Exception as e:
        logger.exception("Failed to create embeddings: %s", e)
        raise
    logger.info("Starting embedding creation for %d chunks", len(chunks))
    try:
        emb_resp = openai.Embedding.create(model="text-embedding-3-small", input=chunks)
        embeddings = [d["embedding"] for d in emb_resp["data"]]
        logger.info("Created %d embeddings", len(embeddings))
    except Exception as e:
        logger.exception("Failed to create embeddings: %s", e)
        raise
=======
    logger.info("Starting embedding creation for %d chunks", len(chunks))
    try:
        emb_resp = openai.Embedding.create(model="text-embedding-ada-002", input=chunks)
        embeddings = [d["embedding"] for d in emb_resp["data"]]
        logger.info("Created %d embeddings", len(embeddings))
    except Exception as e:
        logger.exception("Failed to create embeddings: %s", e)
        raise
