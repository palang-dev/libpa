import array
from collections.abc import Sequence

U64Buf = Sequence[int] | array.array | memoryview
I64Buf = Sequence[int] | array.array | memoryview
F64Buf = Sequence[float] | array.array | memoryview
TextLike = str | bytes | bytearray | memoryview

def bm25_idf(n_docs: int, df: int) -> float: ...
def tokenize_hashes(text: TextLike) -> array.array: ...
def score_csr_batch(
    doc_tokens: U64Buf,
    doc_offsets: I64Buf,
    q_terms: U64Buf,
    q_idfs: F64Buf,
    avgdl: float,
    *,
    k1: float = 1.5,
    b: float = 0.75,
    out_scores: array.array | memoryview | None = None,
) -> array.array | memoryview: ...
def topk_csr_batch(
    doc_tokens: U64Buf,
    doc_offsets: I64Buf,
    q_terms: U64Buf,
    q_idfs: F64Buf,
    avgdl: float,
    k: int,
    *,
    k1: float = 1.5,
    b: float = 0.75,
    out_indices: array.array | memoryview | None = None,
    out_scores: array.array | memoryview | None = None,
) -> tuple[array.array | memoryview, array.array | memoryview, int]: ...

class BM25Index:
    k1: float
    b: float
    def __init__(
        self,
        corpus: Sequence[str | bytes | Sequence[int]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None: ...
    def __len__(self) -> int: ...
    @property
    def avgdl(self) -> float: ...
    @property
    def csr_buffers(self) -> tuple[array.array, array.array]: ...
    def encode_query(self, query: str | bytes | Sequence[int]) -> tuple[array.array, array.array]: ...
    def score_doc(self, query: str | bytes | Sequence[int], doc_index: int) -> float: ...
    def score_all(
        self,
        query: str | bytes | Sequence[int],
        *,
        out_scores: array.array | memoryview | None = None,
    ) -> array.array | memoryview: ...
    def top_k(self, query: str | bytes | Sequence[int], k: int = 10) -> list[tuple[int, float]]: ...
