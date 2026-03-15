import os
import pickle
import json
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from models import Course, CourseChunk
from sentence_transformers import SentenceTransformer


@dataclass
class SearchResults:
    """Container for search results with metadata"""
    documents: List[str]
    metadata: List[Dict[str, Any]]
    distances: List[float]
    error: Optional[str] = None

    @classmethod
    def from_faiss(cls, docs: List[str], metas: List[Dict], dists: List[float]) -> 'SearchResults':
        """Create SearchResults from FAISS query results"""
        return cls(
            documents=docs,
            metadata=metas,
            distances=dists
        )

    @classmethod
    def empty(cls, error_msg: str) -> 'SearchResults':
        """Create empty results with error message"""
        return cls(documents=[], metadata=[], distances=[], error=error_msg)

    def is_empty(self) -> bool:
        """Check if results are empty"""
        return len(self.documents) == 0


class VectorStore:
    """Vector storage using FAISS for course content and metadata"""

    def __init__(self, faiss_path: str, embedding_model: str, max_results: int = 5):
        self.faiss_path = faiss_path
        self.max_results = max_results
        self.dimension = 384  # all-MiniLM-L6-v2 produces 384-dim embeddings

        # Initialize sentence transformer
        self.embedding_model = SentenceTransformer(embedding_model)

        # Create storage directory if it doesn't exist
        os.makedirs(faiss_path, exist_ok=True)

        # Initialize FAISS indexes and document stores
        self.course_catalog_index: Optional[faiss.IndexFlatIP] = None
        self.course_content_index: Optional[faiss.IndexFlatIP] = None

        # Document storage (index position -> document/metadata)
        self.course_catalog_docs: List[Dict[str, Any]] = []
        self.course_content_docs: List[Dict[str, Any]] = []

        # Load existing indexes if available
        self._load_indexes()

    def _load_indexes(self):
        """Load existing FAISS indexes and document stores from disk"""
        catalog_index_path = os.path.join(self.faiss_path, "course_catalog.index")
        catalog_docs_path = os.path.join(self.faiss_path, "course_catalog_docs.pkl")
        content_index_path = os.path.join(self.faiss_path, "course_content.index")
        content_docs_path = os.path.join(self.faiss_path, "course_content_docs.pkl")

        # Load course catalog
        if os.path.exists(catalog_index_path) and os.path.exists(catalog_docs_path):
            self.course_catalog_index = faiss.read_index(catalog_index_path)
            with open(catalog_docs_path, 'rb') as f:
                self.course_catalog_docs = pickle.load(f)

        # Load course content
        if os.path.exists(content_index_path) and os.path.exists(content_docs_path):
            self.course_content_index = faiss.read_index(content_index_path)
            with open(content_docs_path, 'rb') as f:
                self.course_content_docs = pickle.load(f)

    def _save_indexes(self):
        """Save FAISS indexes and document stores to disk"""
        catalog_index_path = os.path.join(self.faiss_path, "course_catalog.index")
        catalog_docs_path = os.path.join(self.faiss_path, "course_catalog_docs.pkl")
        content_index_path = os.path.join(self.faiss_path, "course_content.index")
        content_docs_path = os.path.join(self.faiss_path, "course_content_docs.pkl")

        if self.course_catalog_index is not None:
            faiss.write_index(self.course_catalog_index, catalog_index_path)
            with open(catalog_docs_path, 'wb') as f:
                pickle.dump(self.course_catalog_docs, f)

        if self.course_content_index is not None:
            faiss.write_index(self.course_content_index, content_index_path)
            with open(content_docs_path, 'wb') as f:
                pickle.dump(self.course_content_docs, f)

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
        # Normalize for cosine similarity (inner product)
        faiss.normalize_L2(embeddings)
        return embeddings

    def search(self,
               query: str,
               course_name: Optional[str] = None,
               lesson_number: Optional[int] = None,
               limit: Optional[int] = None) -> SearchResults:
        """
        Main search interface that handles course resolution and content search.

        Args:
            query: What to search for in course content
            course_name: Optional course name/title to filter by
            lesson_number: Optional lesson number to filter by
            limit: Maximum results to return

        Returns:
            SearchResults object with documents and metadata
        """
        # Step 1: Resolve course name if provided
        course_title = None
        if course_name:
            course_title = self._resolve_course_name(course_name)
            if not course_title:
                return SearchResults.empty(f"No course found matching '{course_name}'")

        # Step 2: Build filter for content search
        filter_func = self._build_filter_func(course_title, lesson_number)

        # Step 3: Search course content
        search_limit = limit if limit is not None else self.max_results

        if self.course_content_index is None or self.course_content_index.ntotal == 0:
            return SearchResults.empty("No content indexed yet")

        try:
            query_embedding = self._get_embeddings([query])

            # Search the index
            distances, indices = self.course_content_index.search(query_embedding, min(search_limit * 2, self.course_content_index.ntotal))

            # Filter results and collect
            documents = []
            metadata = []
            filtered_distances = []

            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0:
                    continue
                doc = self.course_content_docs[idx]
                if filter_func(doc['metadata']):
                    documents.append(doc['text'])
                    metadata.append(doc['metadata'])
                    filtered_distances.append(float(dist))
                    if len(documents) >= search_limit:
                        break

            return SearchResults.from_faiss(documents, metadata, filtered_distances)
        except Exception as e:
            return SearchResults.empty(f"Search error: {str(e)}")

    def _resolve_course_name(self, course_name: str) -> Optional[str]:
        """Use vector search to find best matching course by name"""
        if self.course_catalog_index is None or self.course_catalog_index.ntotal == 0:
            return None

        try:
            query_embedding = self._get_embeddings([course_name])
            distances, indices = self.course_catalog_index.search(query_embedding, 1)

            if indices[0][0] >= 0:
                doc = self.course_catalog_docs[indices[0][0]]
                return doc['metadata']['title']
        except Exception as e:
            print(f"Error resolving course name: {e}")

        return None

    def _build_filter_func(self, course_title: Optional[str], lesson_number: Optional[int]):
        """Build filter function from search parameters"""
        def filter_func(metadata: Dict) -> bool:
            if not course_title and lesson_number is None:
                return True

            if course_title and lesson_number is not None:
                return metadata.get('course_title') == course_title and metadata.get('lesson_number') == lesson_number

            if course_title:
                return metadata.get('course_title') == course_title

            return metadata.get('lesson_number') == lesson_number

        return filter_func

    def add_course_metadata(self, course: Course):
        """Add course information to the catalog for semantic search"""
        # Build lessons metadata
        lessons_metadata = []
        for lesson in course.lessons:
            lessons_metadata.append({
                "lesson_number": lesson.lesson_number,
                "lesson_title": lesson.title,
                "lesson_link": lesson.lesson_link
            })

        metadata = {
            "title": course.title,
            "instructor": course.instructor,
            "course_link": course.course_link,
            "lessons_json": json.dumps(lessons_metadata),
            "lesson_count": len(course.lessons)
        }

        # Generate embedding
        embedding = self._get_embeddings([course.title])

        # Add to index
        if self.course_catalog_index is None:
            self.course_catalog_index = faiss.IndexFlatIP(self.dimension)

        self.course_catalog_index.add(embedding)
        self.course_catalog_docs.append({
            "text": course.title,
            "metadata": metadata
        })

        # Save to disk
        self._save_indexes()

    def add_course_content(self, chunks: List[CourseChunk]):
        """Add course content chunks to the vector store"""
        if not chunks:
            return

        documents = [chunk.content for chunk in chunks]
        metadatas = [{
            "course_title": chunk.course_title,
            "lesson_number": chunk.lesson_number,
            "chunk_index": chunk.chunk_index
        } for chunk in chunks]

        # Generate embeddings
        embeddings = self._get_embeddings(documents)

        # Add to index
        if self.course_content_index is None:
            self.course_content_index = faiss.IndexFlatIP(self.dimension)

        self.course_content_index.add(embeddings)

        # Store documents
        for doc, meta in zip(documents, metadatas):
            self.course_content_docs.append({
                "text": doc,
                "metadata": meta
            })

        # Save to disk
        self._save_indexes()

    def clear_all_data(self):
        """Clear all data from both indexes"""
        self.course_catalog_index = None
        self.course_content_index = None
        self.course_catalog_docs = []
        self.course_content_docs = []

        # Remove files
        catalog_index_path = os.path.join(self.faiss_path, "course_catalog.index")
        catalog_docs_path = os.path.join(self.faiss_path, "course_catalog_docs.pkl")
        content_index_path = os.path.join(self.faiss_path, "course_content.index")
        content_docs_path = os.path.join(self.faiss_path, "course_content_docs.pkl")

        for path in [catalog_index_path, catalog_docs_path, content_index_path, content_docs_path]:
            if os.path.exists(path):
                os.remove(path)

    def get_existing_course_titles(self) -> List[str]:
        """Get all existing course titles from the vector store"""
        titles = []
        for doc in self.course_catalog_docs:
            titles.append(doc['metadata']['title'])
        return titles

    def get_course_count(self) -> int:
        """Get the total number of courses in the vector store"""
        return len(self.course_catalog_docs)

    def get_all_courses_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata for all courses in the vector store"""
        parsed_metadata = []
        for doc in self.course_catalog_docs:
            course_meta = doc['metadata'].copy()
            if 'lessons_json' in course_meta:
                course_meta['lessons'] = json.loads(course_meta['lessons_json'])
                del course_meta['lessons_json']
            parsed_metadata.append(course_meta)
        return parsed_metadata

    def get_course_link(self, course_title: str) -> Optional[str]:
        """Get course link for a given course title"""
        for doc in self.course_catalog_docs:
            if doc['metadata']['title'] == course_title:
                return doc['metadata'].get('course_link')
        return None

    def get_lesson_link(self, course_title: str, lesson_number: int) -> Optional[str]:
        """Get lesson link for a given course title and lesson number"""
        for doc in self.course_catalog_docs:
            if doc['metadata']['title'] == course_title:
                lessons_json = doc['metadata'].get('lessons_json')
                if lessons_json:
                    lessons = json.loads(lessons_json)
                    for lesson in lessons:
                        if lesson.get('lesson_number') == lesson_number:
                            return lesson.get('lesson_link')
        return None
