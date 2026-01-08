from sentence_transformers import SentenceTransformer

def get_embedding_model(model_name='all-mpnet-base-v2'):
    """Return a SentenceTransformer embedding model instance."""
    return SentenceTransformer(model_name)