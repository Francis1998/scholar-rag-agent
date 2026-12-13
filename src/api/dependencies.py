"""Application dependency wiring for local runtime components."""

from functools import partial
from pathlib import Path

from agent.answer_reviews import AnswerReviewService
from agent.executor import Executor
from agent.observer import QueryAnalyzer
from agent.planner import Planner
from agent.research_worksheet import ResearchWorksheetService
from agent.retrieval_comparison import RetrievalComparator
from agent.runner import AgentRunner
from agent.safety import SafetyLimits
from config import Settings, load_settings
from ingestion.pipeline import IngestionPipeline
from ingestion.reference_import import SQLiteReferenceImports
from llm.router import RoutingLLMAdapter, build_model_router
from retrieval.citations import CitationGrounder
from retrieval.dense import DenseRetriever
from retrieval.graph import GraphRAGBuilder
from retrieval.hybrid import HybridRetriever
from retrieval.hyde import HyDEExpander
from retrieval.multihop import MultiHopRetriever
from retrieval.rerank import AdaptiveReranker
from retrieval.sparse import BM25Retriever
from storage.answer_reviews import SQLiteAnswerReviews
from storage.collection_duplicates import SQLiteCollectionDuplicates
from storage.corpus_drift import SQLiteCorpusDrift
from storage.data_extraction import SQLiteDataExtraction
from storage.document_catalog import SQLiteDocumentCatalog
from storage.document_chunks import SQLiteDocumentChunks
from storage.document_store import SQLiteDocumentStore
from storage.dual_screening import SQLiteDualScreening
from storage.event_log import SQLiteEventLog
from storage.evidence_annotations import SQLiteEvidenceAnnotations
from storage.evidence_export import EvidenceExporter, SQLiteEvidenceReader
from storage.graph_store import SQLiteGraphStore
from storage.literal_search import SQLiteLiteralSearch
from storage.paper_collections import SQLitePaperCollections
from storage.paper_screening import SQLitePaperScreening
from storage.review_notebook import SQLiteReviewNotebook
from storage.risk_of_bias import SQLiteRiskOfBias
from storage.run_comparison import SavedRunComparator
from storage.run_history import SQLiteRunHistory
from storage.saved_bibliography import SQLiteSavedBibliography
from storage.source_context import SQLiteSourceContext


class AppContainer:
    """Container for API runtime dependencies."""

    def __init__(self, settings: Settings) -> None:
        """Create local-first runtime dependencies."""
        database_path = Path(settings.database_path)
        self.event_log = SQLiteEventLog(database_path)
        self.evidence_exporter = EvidenceExporter(self.event_log)
        self.saved_run_evidence = SQLiteEvidenceReader(database_path)
        self.saved_bibliography = SQLiteSavedBibliography(database_path)
        self.run_comparator = SavedRunComparator(self.evidence_exporter)
        self.corpus_drift = SQLiteCorpusDrift(database_path)
        self.run_history = SQLiteRunHistory(database_path)
        review_store = SQLiteAnswerReviews(database_path)
        self.answer_reviews = AnswerReviewService(self.evidence_exporter, review_store)
        self.notebook_reviews = AnswerReviewService(self.saved_run_evidence, review_store)
        self.evidence_annotations = SQLiteEvidenceAnnotations(database_path)
        self.review_notebook = SQLiteReviewNotebook(database_path)
        self.document_store = SQLiteDocumentStore(database_path)
        self.document_catalog = SQLiteDocumentCatalog(database_path)
        self.document_chunks = SQLiteDocumentChunks(database_path)
        self.source_context = SQLiteSourceContext(database_path)
        self.literal_search = SQLiteLiteralSearch(database_path)
        self.paper_collections = SQLitePaperCollections(database_path)
        self.collection_duplicates = SQLiteCollectionDuplicates(database_path)
        self.paper_screening = SQLitePaperScreening(database_path)
        self.dual_screening = SQLiteDualScreening(self.paper_screening, database_path)
        self.data_extraction = SQLiteDataExtraction(self.paper_screening, database_path)
        self.risk_of_bias = SQLiteRiskOfBias(database_path, self.paper_collections)
        self.graph_store = SQLiteGraphStore(database_path)
        self.llm = RoutingLLMAdapter(build_model_router(settings))
        self.hybrid_retriever = HybridRetriever(
            dense_retriever=DenseRetriever(),
            sparse_retriever=BM25Retriever(),
            hyde_expander=HyDEExpander(),
        )
        existing_chunks = self.document_store.list_chunks()
        if existing_chunks:
            self.hybrid_retriever.add_chunks(existing_chunks)
        self.graph_builder = GraphRAGBuilder(self.graph_store)
        self.ingestion_pipeline = IngestionPipeline(
            document_store=self.document_store,
            hybrid_retriever=self.hybrid_retriever,
            graph_builder=self.graph_builder,
        )
        self.reference_imports = SQLiteReferenceImports(
            database_path,
            self.paper_collections,
            partial(self.ingestion_pipeline.ingest_documents, insert_only=True),
        )
        executor = Executor(
            retriever=self.hybrid_retriever,
            multihop_retriever=MultiHopRetriever(self.graph_store, max_depth=settings.max_hops),
            reranker=AdaptiveReranker(),
            llm=self.llm,
            grounder=CitationGrounder(),
        )
        self.runner = AgentRunner(
            agent_id=settings.agent_id,
            event_log=self.event_log,
            analyzer=QueryAnalyzer(),
            planner=Planner(),
            executor=executor,
            safety_limits=SafetyLimits(
                retrieval_timeout_seconds=settings.retrieval_timeout_seconds,
                reasoning_timeout_seconds=settings.reasoning_timeout_seconds,
                max_source_docs=settings.max_source_docs,
                max_hops=settings.max_hops,
            ),
        )
        self.worksheets = ResearchWorksheetService(self.runner, self.paper_collections)
        self.retrieval_comparator = RetrievalComparator(self.runner, self.paper_collections)


def create_container(settings: Settings | None = None) -> AppContainer:
    """Create a dependency container from settings."""
    return AppContainer(settings or load_settings())
