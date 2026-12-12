from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
MODEL_ID = f"{MODEL_NAME}@{MODEL_REVISION}"


def load_model():
    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device="cpu")
