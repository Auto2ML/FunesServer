# Funes Enhancement Implementation Plan

**Created:** 2026-02-14
**Purpose:** Strategic roadmap to differentiate Funes as a deep semantic memory and knowledge graph system
**Target Position:** "The knowledge graph for everything you've ever learned, discussed, or discovered"

---

## Executive Summary

This plan transforms Funes from a basic RAG-enhanced memory system into a sophisticated personal knowledge graph platform that competes on **memory depth, semantic understanding, and privacy** rather than task automation.

**Key Differentiators:**
- Deep semantic search (vs chronological logs like OpenClaw)
- Graph-based knowledge representation (vs flat text storage)
- Research/learning focus (vs productivity/task execution)
- Privacy-first local architecture (vs cloud-dependent systems)

---

## Phase 1: Foundation Enhancements (High Impact, Medium Effort)

**Timeline:** 4-6 weeks
**Goal:** Improve core RAG and add learning capabilities

### 1.1 Hybrid Search Implementation

**Priority:** CRITICAL
**Impact:** 40% improvement in retrieval accuracy
**Effort:** 2 weeks

#### Technical Specification

**Current State:**
- Dense vector embeddings only (all-MiniLM-L6-v2)
- Cosine similarity search
- Single ranking method

**Target State:**
- Dense vectors (semantic) + Sparse vectors (keyword/BM25)
- Hybrid ranking with reranking layer
- Multi-stage retrieval pipeline

#### Implementation Steps

**Step 1: Add Sparse Vector Support (Week 1)**

1. **Install dependencies:**
```bash
pip install rank-bm25 splade
```

2. **Update `requirements.txt`:**
```
rank-bm25>=0.2.2
sentence-transformers>=2.3.0  # Already present
```

3. **Modify `database.py`:**
```python
# Add new table for sparse vectors
CREATE TABLE IF NOT EXISTS memories_sparse (
    id SERIAL PRIMARY KEY,
    memory_id INTEGER REFERENCES memories(id) ON DELETE CASCADE,
    sparse_vector JSONB,  -- Store sparse vector as JSON
    bm25_score FLOAT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

# Add indexes
CREATE INDEX idx_memories_sparse_memory_id ON memories_sparse(memory_id);
CREATE INDEX idx_memories_sparse_vector ON memories_sparse USING gin(sparse_vector);
```

4. **Create new module `hybrid_search.py`:**
```python
"""
Hybrid search combining dense and sparse retrieval
"""
import logging
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger('HybridSearch')

class HybridSearchManager:
    """Combines dense vector search with BM25 sparse search"""

    def __init__(self, embedding_model, alpha=0.5):
        """
        Args:
            embedding_model: SentenceTransformer instance
            alpha: Weight for dense vs sparse (0.5 = equal weight)
        """
        self.embedding_model = embedding_model
        self.alpha = alpha  # Weight for dense vectors
        self.beta = 1 - alpha  # Weight for sparse vectors
        self.bm25 = None
        self.corpus_tokens = []

    def index_corpus(self, documents):
        """Build BM25 index from documents"""
        # Tokenize documents
        self.corpus_tokens = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        logger.info(f"Indexed {len(documents)} documents for BM25")

    def search(self, query, dense_results, k=5):
        """
        Hybrid search combining dense and sparse results

        Args:
            query: Search query string
            dense_results: Results from vector similarity search
            k: Number of results to return

        Returns:
            Reranked results with hybrid scores
        """
        # Get BM25 scores
        query_tokens = query.lower().split()
        sparse_scores = self.bm25.get_scores(query_tokens)

        # Normalize scores to [0, 1]
        dense_scores = np.array([r['similarity'] for r in dense_results])
        dense_norm = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min() + 1e-10)

        sparse_norm = (sparse_scores - sparse_scores.min()) / (sparse_scores.max() - sparse_scores.min() + 1e-10)

        # Combine scores
        hybrid_scores = self.alpha * dense_norm + self.beta * sparse_norm

        # Rerank and return top k
        top_k_indices = np.argsort(hybrid_scores)[-k:][::-1]

        results = []
        for idx in top_k_indices:
            result = dense_results[idx].copy()
            result['hybrid_score'] = hybrid_scores[idx]
            result['dense_score'] = dense_scores[idx]
            result['sparse_score'] = sparse_scores[idx]
            results.append(result)

        return results
```

5. **Update `memory_manager.py`:**
```python
from hybrid_search import HybridSearchManager

class DualMemoryManager:
    def __init__(self):
        # ... existing code ...
        self.hybrid_search = HybridSearchManager(
            self.embedding_manager.embedding_model,
            alpha=0.6  # Prefer dense vectors slightly
        )

    def retrieve_from_long_term_memory(self, query, top_k=3):
        """Enhanced with hybrid search"""
        # Get dense vector results (existing code)
        dense_results = self.database.search_similar_memories(
            query_embedding,
            top_k=top_k * 2  # Get more candidates
        )

        # Apply hybrid reranking
        hybrid_results = self.hybrid_search.search(
            query,
            dense_results,
            k=top_k
        )

        return hybrid_results
```

6. **Add configuration to `config.py`:**
```python
HYBRID_SEARCH_CONFIG = {
    'enabled': True,
    'alpha': 0.6,  # Dense vector weight (0.6 dense, 0.4 sparse)
    'sparse_method': 'bm25',  # or 'splade' for neural sparse
    'rerank_top_k': 10  # Retrieve more, rerank to top_k
}
```

**Step 2: Add Reranking Layer (Week 2)**

1. **Install cross-encoder for reranking:**
```bash
pip install sentence-transformers
```

2. **Create `reranker.py`:**
```python
"""
Cross-encoder reranking for final result refinement
"""
from sentence_transformers import CrossEncoder
import logging

logger = logging.getLogger('Reranker')

class MemoryReranker:
    """Rerank search results using cross-encoder"""

    def __init__(self, model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.model = CrossEncoder(model_name)
        logger.info(f"Loaded reranker: {model_name}")

    def rerank(self, query, candidates, top_k=3):
        """
        Rerank candidates using cross-encoder

        Args:
            query: Original search query
            candidates: List of candidate results from hybrid search
            top_k: Final number of results to return

        Returns:
            Reranked top_k results
        """
        # Prepare query-document pairs
        pairs = [[query, c['content']] for c in candidates]

        # Get cross-encoder scores
        scores = self.model.predict(pairs)

        # Add scores and sort
        for candidate, score in zip(candidates, scores):
            candidate['rerank_score'] = float(score)

        # Sort by rerank score
        reranked = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)

        return reranked[:top_k]
```

3. **Update `hybrid_search.py` to integrate reranking:**
```python
from reranker import MemoryReranker

class HybridSearchManager:
    def __init__(self, embedding_model, alpha=0.5, use_reranking=True):
        # ... existing code ...
        self.use_reranking = use_reranking
        if use_reranking:
            self.reranker = MemoryReranker()

    def search(self, query, dense_results, k=5):
        # ... existing hybrid scoring ...

        if self.use_reranking:
            # Get top 2*k candidates
            candidates = results[:k * 2]
            # Rerank to final k
            results = self.reranker.rerank(query, candidates, top_k=k)

        return results
```

#### Success Criteria

- [ ] BM25 sparse vectors stored in database
- [ ] Hybrid search combines dense + sparse scores
- [ ] Cross-encoder reranking implemented
- [ ] Retrieval accuracy improved by 30%+ in testing
- [ ] Configuration options in `config.py`
- [ ] Logging shows score breakdowns (dense/sparse/rerank)

#### Testing Plan

```python
# Test script: test_hybrid_search.py
test_queries = [
    "What is the weather in Paris?",  # Should use weather tool
    "Python async programming",  # Semantic understanding
    "Django deployment tutorial",  # Keyword matching
    "machine learning algorithms I discussed",  # Mixed
]

# Compare results:
# - Dense only (current)
# - Hybrid (dense + sparse)
# - Hybrid + reranking
# Measure: precision@3, recall@5, user satisfaction
```

---

### 1.2 Agentic Memory with Learning

**Priority:** HIGH
**Impact:** Unique differentiation from competitors
**Effort:** 3 weeks

#### Technical Specification

**Goal:** Memory system that learns from usage patterns and adapts retrieval

**New Capabilities:**
1. Track memory usefulness (feedback loop)
2. Learn user preferences over time
3. Automatic memory consolidation
4. Memory importance scoring
5. Forgetting mechanism (decay unused memories)

#### Implementation Steps

**Step 1: Add Feedback Tracking (Week 1)**

1. **Extend database schema in `database.py`:**
```python
# Add to __init__ method:
CREATE TABLE IF NOT EXISTS memory_feedback (
    id SERIAL PRIMARY KEY,
    memory_id INTEGER REFERENCES memories(id) ON DELETE CASCADE,
    query TEXT NOT NULL,
    was_useful BOOLEAN,
    user_rating INTEGER CHECK (user_rating BETWEEN 1 AND 5),
    context_match FLOAT,  -- How well did context match query
    feedback_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    session_id TEXT
);

CREATE TABLE IF NOT EXISTS user_preferences (
    id SERIAL PRIMARY KEY,
    preference_key TEXT UNIQUE NOT NULL,
    preference_value JSONB,
    learned_from TEXT,  -- Which interaction taught us this
    confidence FLOAT DEFAULT 0.5,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS memory_importance (
    memory_id INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    base_importance FLOAT DEFAULT 0.5,
    usage_count INTEGER DEFAULT 0,
    last_accessed TIMESTAMP,
    recency_boost FLOAT DEFAULT 1.0,
    final_importance FLOAT GENERATED ALWAYS AS (
        base_importance * (1 + LOG(usage_count + 1) * 0.1) * recency_boost
    ) STORED
);
```

2. **Create `learning_system.py`:**
```python
"""
Agentic memory learning system
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import json

logger = logging.getLogger('LearningSystem')

class MemoryLearningSystem:
    """Learns from memory usage and adapts retrieval"""

    def __init__(self, db_manager):
        self.db = db_manager
        self.preferences = self._load_preferences()

    def _load_preferences(self) -> Dict:
        """Load learned user preferences"""
        prefs = self.db.get_user_preferences()
        logger.info(f"Loaded {len(prefs)} user preferences")
        return prefs

    def record_memory_usage(self, memory_id: int, query: str,
                           was_useful: bool, session_id: str):
        """
        Record that a memory was retrieved and whether it was useful

        Args:
            memory_id: ID of retrieved memory
            query: Query that triggered retrieval
            was_useful: Whether memory helped answer query
            session_id: Current session identifier
        """
        self.db.record_memory_feedback(
            memory_id=memory_id,
            query=query,
            was_useful=was_useful,
            session_id=session_id
        )

        # Update importance score
        self.db.increment_memory_usage(memory_id)

        logger.debug(f"Recorded usage for memory {memory_id}: useful={was_useful}")

    def learn_preference(self, key: str, value: any, context: str):
        """
        Learn a user preference

        Examples:
            - Preferred response length (concise vs detailed)
            - Topic interests
            - Tool preferences
            - Format preferences (code examples vs explanations)
        """
        self.db.store_preference(
            key=key,
            value=json.dumps(value),
            learned_from=context
        )
        self.preferences[key] = value
        logger.info(f"Learned preference: {key} = {value}")

    def adjust_memory_importance(self, memory_id: int,
                                 adjustment: float, reason: str):
        """
        Manually adjust memory importance

        Args:
            memory_id: Memory to adjust
            adjustment: +/- adjustment to importance (e.g., 0.2)
            reason: Why this adjustment was made
        """
        current = self.db.get_memory_importance(memory_id)
        new_importance = max(0.0, min(1.0, current + adjustment))

        self.db.update_memory_importance(memory_id, new_importance)
        logger.info(f"Adjusted memory {memory_id} importance: "
                   f"{current:.2f} -> {new_importance:.2f} ({reason})")

    def apply_recency_decay(self):
        """
        Apply time-based decay to memory importance
        Called periodically (daily cron job)
        """
        # Decay formula: newer memories get boost
        # boost = 1.0 for today, 0.9 for last week, 0.5 for last month, etc.

        memories = self.db.get_all_memory_importance()
        now = datetime.now()

        for memory_id, last_accessed in memories:
            if last_accessed:
                days_ago = (now - last_accessed).days

                # Exponential decay
                if days_ago < 7:
                    boost = 1.0
                elif days_ago < 30:
                    boost = 0.9
                elif days_ago < 90:
                    boost = 0.7
                elif days_ago < 365:
                    boost = 0.5
                else:
                    boost = 0.3

                self.db.update_recency_boost(memory_id, boost)

        logger.info(f"Applied recency decay to {len(memories)} memories")

    def consolidate_similar_memories(self, similarity_threshold=0.95):
        """
        Find and merge highly similar memories

        Args:
            similarity_threshold: Cosine similarity threshold for merging
        """
        # Find duplicate or near-duplicate memories
        duplicates = self.db.find_similar_memory_pairs(similarity_threshold)

        consolidated_count = 0
        for mem1_id, mem2_id, similarity in duplicates:
            # Merge metadata and keep higher importance one
            self.db.merge_memories(mem1_id, mem2_id)
            consolidated_count += 1

        logger.info(f"Consolidated {consolidated_count} similar memories")
        return consolidated_count

    def get_adaptive_top_k(self, query: str, base_k: int = 3) -> int:
        """
        Adaptively determine how many memories to retrieve
        based on query complexity and user preferences

        Args:
            query: User query
            base_k: Base number of memories

        Returns:
            Adjusted k value
        """
        # Simple heuristic: longer queries = more context needed
        query_length = len(query.split())

        if query_length < 5:
            return base_k
        elif query_length < 15:
            return base_k + 1
        else:
            return base_k + 2

    def explain_retrieval(self, memory: Dict) -> str:
        """
        Generate explanation for why this memory was retrieved

        Args:
            memory: Retrieved memory with scores

        Returns:
            Human-readable explanation
        """
        explanations = []

        if memory.get('hybrid_score', 0) > 0.8:
            explanations.append("highly relevant to your query")

        importance = memory.get('importance', 0.5)
        if importance > 0.7:
            explanations.append("frequently used in past conversations")

        if memory.get('recency_boost', 0) > 0.9:
            explanations.append("recent discussion")

        if not explanations:
            explanations.append("semantically related")

        return f"Retrieved because: {', '.join(explanations)}"
```

**Step 2: Integrate with Memory Manager (Week 2)**

1. **Update `memory_manager.py`:**
```python
from learning_system import MemoryLearningSystem

class DualMemoryManager:
    def __init__(self):
        # ... existing code ...
        self.learning_system = MemoryLearningSystem(self.database)
        self.session_id = self._generate_session_id()

    def retrieve_from_long_term_memory(self, query, top_k=None):
        """Enhanced with adaptive retrieval"""
        # Adaptive top_k
        if top_k is None:
            top_k = self.learning_system.get_adaptive_top_k(query)

        # Retrieve with importance weighting
        results = self.hybrid_search.search(query, top_k=top_k)

        # Add importance scores
        for result in results:
            importance = self.database.get_memory_importance(result['id'])
            result['importance'] = importance
            result['explanation'] = self.learning_system.explain_retrieval(result)

        # Re-rank by final score (hybrid + importance)
        for result in results:
            result['final_score'] = (
                result.get('hybrid_score', 0) * 0.7 +
                result.get('importance', 0.5) * 0.3
            )

        results.sort(key=lambda x: x['final_score'], reverse=True)

        # Record retrieval for learning
        for result in results[:top_k]:
            self.learning_system.record_memory_usage(
                memory_id=result['id'],
                query=query,
                was_useful=True,  # Assume useful, can be corrected later
                session_id=self.session_id
            )

        return results[:top_k]
```

**Step 3: Add User Feedback Interface (Week 3)**

1. **Update `interface.py` to collect feedback:**
```python
def create_memory_feedback_ui():
    """UI for rating memory usefulness"""
    with gr.Tab("Memory Learning"):
        gr.Markdown("### Help Funes Learn")
        gr.Markdown("Rate the usefulness of retrieved memories to improve future retrievals")

        with gr.Row():
            memory_id = gr.Number(label="Memory ID", precision=0)
            rating = gr.Slider(1, 5, step=1, label="Usefulness (1-5)")
            feedback_btn = gr.Button("Submit Feedback")

        feedback_output = gr.Textbox(label="Status")

        def submit_feedback(mem_id, rating_val):
            memory_manager.learning_system.record_memory_usage(
                memory_id=int(mem_id),
                query="",  # Could track from session
                was_useful=(rating_val >= 3),
                session_id=memory_manager.session_id
            )
            return f"Feedback recorded for memory {mem_id}"

        feedback_btn.click(
            submit_feedback,
            inputs=[memory_id, rating],
            outputs=[feedback_output]
        )
```

2. **Add automatic preference learning:**
```python
# In memory_manager.py chat processing:
def process_chat_with_learning(self, user_message, conversation_history):
    """Enhanced chat processing with preference learning"""

    # Detect preferences from conversation
    if "show me code" in user_message.lower():
        self.learning_system.learn_preference(
            key="response_style",
            value="code_examples",
            context=f"User requested code in: {user_message[:50]}"
        )

    if "explain in detail" in user_message.lower():
        self.learning_system.learn_preference(
            key="response_length",
            value="detailed",
            context=f"User requested details in: {user_message[:50]}"
        )

    # ... rest of processing ...
```

#### Success Criteria

- [ ] Memory importance scores stored and updated
- [ ] User feedback tracked in database
- [ ] Preference learning detects patterns
- [ ] Adaptive top_k adjusts based on query
- [ ] Memory consolidation removes duplicates
- [ ] Recency decay applied automatically
- [ ] Retrieval explanations generated
- [ ] UI for manual feedback

---

### 1.3 Privacy-First Positioning

**Priority:** MEDIUM (Marketing + Technical)
**Impact:** Market differentiation
**Effort:** 1 week

#### Technical Specification

**Goal:** Strengthen privacy guarantees and communicate them clearly

#### Implementation Steps

**Step 1: Technical Enhancements (3 days)**

1. **Add encryption at rest (optional feature):**

Create `encryption.py`:
```python
"""
Optional encryption for sensitive memories
"""
from cryptography.fernet import Fernet
import base64
import logging
import os

logger = logging.getLogger('Encryption')

class MemoryEncryption:
    """Encrypt/decrypt memories at rest"""

    def __init__(self, key_file='~/.funes/encryption.key'):
        self.key_file = os.path.expanduser(key_file)
        self.cipher = self._load_or_create_key()

    def _load_or_create_key(self):
        """Load existing key or create new one"""
        if os.path.exists(self.key_file):
            with open(self.key_file, 'rb') as f:
                key = f.read()
            logger.info("Loaded encryption key")
        else:
            key = Fernet.generate_key()
            os.makedirs(os.path.dirname(self.key_file), exist_ok=True)
            with open(self.key_file, 'wb') as f:
                f.write(key)
            logger.info("Generated new encryption key")

        return Fernet(key)

    def encrypt(self, text: str) -> str:
        """Encrypt text"""
        encrypted = self.cipher.encrypt(text.encode())
        return base64.b64encode(encrypted).decode()

    def decrypt(self, encrypted_text: str) -> str:
        """Decrypt text"""
        encrypted = base64.b64decode(encrypted_text.encode())
        return self.cipher.decrypt(encrypted).decode()
```

2. **Update `config.py`:**
```python
PRIVACY_CONFIG = {
    'encryption_enabled': False,  # Optional encryption at rest
    'network_isolation': True,  # Block external network calls
    'telemetry_enabled': False,  # No usage tracking
    'localhost_only': True,  # Bind to 127.0.0.1 only
    'secure_delete': False,  # Overwrite deleted memories (slower)
}
```

3. **Add network isolation check:**
```python
# In funes.py or interface.py:
def validate_privacy_settings():
    """Ensure privacy settings are enforced"""
    from config import PRIVACY_CONFIG

    if PRIVACY_CONFIG['localhost_only']:
        # Ensure Gradio binds to localhost only
        server_name = "127.0.0.1"
    else:
        server_name = "0.0.0.0"  # Allow network access

    if PRIVACY_CONFIG['network_isolation']:
        # Warn about tools that require internet
        logger.warning("Network isolation enabled - weather tool will not work")

    return server_name
```

**Step 2: Documentation (2 days)**

1. **Create `PRIVACY.md`:**
```markdown
# Funes Privacy Guarantees

## Core Principles

1. **Local-First**: All data stays on your machine
2. **No Cloud**: No external services, no telemetry
3. **No Tracking**: We don't know what you store
4. **Open Source**: Verify our claims yourself

## What Data is Stored

- Conversation history (PostgreSQL)
- Document embeddings (PostgreSQL)
- User preferences (PostgreSQL)
- Tool execution logs (PostgreSQL)

## What is NEVER Stored or Transmitted

❌ No cloud synchronization
❌ No telemetry or analytics
❌ No external API calls (except tools you enable)
❌ No usage tracking
❌ No crash reports sent anywhere

## Optional Encryption

Enable encryption at rest:

```python
# config.py
PRIVACY_CONFIG = {
    'encryption_enabled': True
}
```

## Network Isolation

Block all external network calls:

```python
# config.py
PRIVACY_CONFIG = {
    'network_isolation': True
}
```

## Compliance

- **GDPR**: You are the data controller
- **HIPAA**: Suitable for protected health information (with encryption)
- **Data Residency**: Data never leaves your jurisdiction

## Verification

```bash
# Check network connections
sudo netstat -tulpn | grep python

# Check database location
psql -U llm -d funes -c "SHOW data_directory;"

# Verify localhost binding
grep -r "0.0.0.0" *.py  # Should find nothing
```
```

2. **Update `README.md` with privacy section:**
```markdown
## 🔐 Privacy First

Unlike cloud LLMs:
- ✅ **100% Local**: Never leaves your machine
- ✅ **Zero Telemetry**: We don't track anything
- ✅ **Open Source**: Audit the code yourself
- ✅ **Your Data**: You own and control everything

Perfect for:
- Medical professionals (HIPAA)
- Legal research (attorney-client privilege)
- Journalists (source protection)
- Researchers (confidential data)
- Anyone who values privacy
```

**Step 3: Marketing Materials (2 days)**

1. **Create comparison chart:**
```markdown
# Funes vs Cloud LLMs

| Feature | ChatGPT/Claude | Funes |
|---------|----------------|-------|
| Data Location | Cloud servers | Your machine |
| Privacy | Terms of Service | 100% yours |
| Memory Persistence | Session-based | Eternal |
| Cost | $20-200/month | Hardware only |
| Offline | ❌ | ✅ |
| Custom Models | ❌ | ✅ Any local LLM |
| Knowledge Graphs | ❌ | ✅ GraphRAG |
| Data Portability | Limited export | PostgreSQL dump |
```

#### Success Criteria

- [ ] Optional encryption implemented
- [ ] Network isolation enforced
- [ ] Privacy documentation written
- [ ] Localhost-only binding default
- [ ] No telemetry code present
- [ ] Marketing materials highlight privacy

---

## Phase 2: Differentiation Features (6-8 weeks)

**Goal:** Implement unique features that competitors lack

### 2.1 GraphRAG Implementation

**Priority:** CRITICAL (Technical Moat)
**Impact:** 90% hallucination reduction (per research)
**Effort:** 4 weeks

#### Technical Specification

**Goal:** Replace/augment vector-only RAG with knowledge graph

**Technology Stack:**
- PostgreSQL + pg_graph (graph extension) OR
- Apache AGE (graph on PostgreSQL) OR
- Neo4j (separate graph database)

**Recommended:** Apache AGE (keeps everything in PostgreSQL)

#### Implementation Steps

**Step 1: Install Apache AGE (Week 1)**

1. **Install AGE extension:**
```bash
# In install.sh or manually:
cd /tmp
git clone https://github.com/apache/age.git
cd age
make install
```

2. **Enable in database:**
```sql
-- As postgres user:
CREATE EXTENSION IF NOT EXISTS age;
LOAD 'age';
SET search_path = ag_catalog, "$user", public;
```

3. **Create graph schema:**
```sql
-- Create graph for Funes knowledge
SELECT create_graph('funes_knowledge');

-- Create vertices (entities)
-- Will store: concepts, topics, people, places, events, etc.

-- Create edges (relationships)
-- Will store: related_to, mentioned_in, discussed_with, etc.
```

**Step 2: Entity Extraction (Week 2)**

1. **Install NER dependencies:**
```bash
pip install spacy transformers
python -m spacy download en_core_web_sm
```

2. **Create `entity_extractor.py`:**
```python
"""
Extract entities and relationships from text
"""
import spacy
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger('EntityExtractor')

class EntityExtractor:
    """Extract named entities from text using spaCy"""

    def __init__(self, model='en_core_web_sm'):
        self.nlp = spacy.load(model)
        logger.info(f"Loaded spaCy model: {model}")

    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities from text

        Returns:
            List of entities with type and text
        """
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'type': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char
            })

        logger.debug(f"Extracted {len(entities)} entities from text")
        return entities

    def extract_relationships(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract relationships between entities

        Returns:
            List of (subject, relation, object) triples
        """
        doc = self.nlp(text)
        relationships = []

        # Simple dependency-based extraction
        for token in doc:
            if token.dep_ in ['nsubj', 'dobj']:
                subject = token.text
                relation = token.head.text

                # Find object
                for child in token.head.children:
                    if child.dep_ == 'dobj' and child != token:
                        object = child.text
                        relationships.append((subject, relation, object))

        logger.debug(f"Extracted {len(relationships)} relationships")
        return relationships

    def extract_concepts(self, text: str) -> List[str]:
        """
        Extract key concepts using noun chunks

        Returns:
            List of concept phrases
        """
        doc = self.nlp(text)
        concepts = [chunk.text for chunk in doc.noun_chunks]

        # Deduplicate and filter
        concepts = list(set([c.lower() for c in concepts if len(c.split()) <= 4]))

        logger.debug(f"Extracted {len(concepts)} concepts")
        return concepts
```

**Step 3: Graph Storage (Week 2-3)**

1. **Create `graph_manager.py`:**
```python
"""
Manage knowledge graph using Apache AGE
"""
import psycopg2
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger('GraphManager')

class KnowledgeGraphManager:
    """Manage Funes knowledge graph using Apache AGE"""

    def __init__(self, db_config):
        self.db_config = db_config
        self.graph_name = 'funes_knowledge'

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(**self.db_config)

    def add_entity(self, entity_text: str, entity_type: str,
                   memory_id: int, properties: Dict = None):
        """
        Add entity node to graph

        Args:
            entity_text: Entity text (e.g., "Python")
            entity_type: Entity type (e.g., "TECHNOLOGY")
            memory_id: Source memory ID
            properties: Additional properties
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                # Check if entity exists
                query = f"""
                SELECT * FROM cypher('{self.graph_name}', $$
                    MATCH (e:Entity {{text: $entity_text}})
                    RETURN e
                $$) as (entity agtype);
                """
                cur.execute(query, {'entity_text': entity_text})

                if cur.fetchone():
                    # Update existing
                    logger.debug(f"Entity exists: {entity_text}")
                    self._update_entity_mention(entity_text, memory_id)
                else:
                    # Create new
                    props = properties or {}
                    props['text'] = entity_text
                    props['type'] = entity_type
                    props['first_mentioned'] = memory_id
                    props['mention_count'] = 1

                    query = f"""
                    SELECT * FROM cypher('{self.graph_name}', $$
                        CREATE (e:Entity {{
                            text: '{entity_text}',
                            type: '{entity_type}',
                            first_mentioned: {memory_id},
                            mention_count: 1
                        }})
                        RETURN e
                    $$) as (entity agtype);
                    """
                    cur.execute(query)
                    logger.info(f"Created entity: {entity_text} ({entity_type})")

            conn.commit()

    def add_relationship(self, subject: str, relation: str,
                        object: str, memory_id: int):
        """
        Add relationship edge between entities

        Args:
            subject: Subject entity
            relation: Relationship type
            object: Object entity
            memory_id: Source memory ID
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                query = f"""
                SELECT * FROM cypher('{self.graph_name}', $$
                    MATCH (s:Entity {{text: '{subject}'}})
                    MATCH (o:Entity {{text: '{object}'}})
                    CREATE (s)-[r:RELATES {{
                        type: '{relation}',
                        memory_id: {memory_id}
                    }}]->(o)
                    RETURN r
                $$) as (relationship agtype);
                """
                try:
                    cur.execute(query)
                    conn.commit()
                    logger.info(f"Created relationship: {subject} -{relation}-> {object}")
                except Exception as e:
                    logger.error(f"Error creating relationship: {e}")

    def find_related_entities(self, entity_text: str,
                             max_depth: int = 2) -> List[Dict]:
        """
        Find entities related to given entity

        Args:
            entity_text: Starting entity
            max_depth: Maximum graph traversal depth

        Returns:
            List of related entities with relationships
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                query = f"""
                SELECT * FROM cypher('{self.graph_name}', $$
                    MATCH (e:Entity {{text: '{entity_text}'}})-[r*1..{max_depth}]-(related)
                    RETURN related, r
                $$) as (entity agtype, relationships agtype);
                """
                cur.execute(query)
                results = cur.fetchall()

                logger.info(f"Found {len(results)} related entities for: {entity_text}")
                return results

    def get_entity_context(self, entity_text: str) -> Dict:
        """
        Get full context for an entity (neighbors, relationships, mentions)

        Args:
            entity_text: Entity to get context for

        Returns:
            Dictionary with entity context
        """
        related = self.find_related_entities(entity_text, max_depth=1)

        # Get memory references
        memory_ids = set()
        for entity, rels in related:
            # Extract memory IDs from relationships
            # (AGE returns agtype, need to parse)
            pass

        return {
            'entity': entity_text,
            'related_entities': related,
            'memory_references': list(memory_ids),
            'relationship_count': len(related)
        }

    def community_detection(self) -> List[List[str]]:
        """
        Detect communities of related entities using graph algorithms

        Returns:
            List of communities (each community is list of entity texts)
        """
        # Implement Louvain or Label Propagation
        # This requires AGE graph analytics capabilities
        logger.info("Running community detection...")

        # Simplified version: find connected components
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                # Use graph traversal to find connected components
                # This is a placeholder - full implementation would use:
                # - Louvain algorithm
                # - Label propagation
                # - Modularity optimization
                pass

        return []
```

**Step 4: GraphRAG Query (Week 3-4)**

1. **Create `graph_rag.py`:**
```python
"""
GraphRAG - Graph-enhanced retrieval augmented generation
"""
import logging
from typing import List, Dict
from entity_extractor import EntityExtractor
from graph_manager import KnowledgeGraphManager

logger = logging.getLogger('GraphRAG')

class GraphRAG:
    """Graph-enhanced RAG system"""

    def __init__(self, entity_extractor, graph_manager,
                 embedding_manager, database):
        self.entity_extractor = entity_extractor
        self.graph = graph_manager
        self.embeddings = embedding_manager
        self.database = database

    def index_memory_in_graph(self, memory_id: int, content: str):
        """
        Extract entities and relationships from memory and add to graph

        Args:
            memory_id: Memory ID
            content: Memory content text
        """
        # Extract entities
        entities = self.entity_extractor.extract_entities(content)

        # Add entities to graph
        for entity in entities:
            self.graph.add_entity(
                entity_text=entity['text'],
                entity_type=entity['type'],
                memory_id=memory_id
            )

        # Extract and add relationships
        relationships = self.entity_extractor.extract_relationships(content)
        for subj, rel, obj in relationships:
            self.graph.add_relationship(subj, rel, obj, memory_id)

        logger.info(f"Indexed memory {memory_id}: "
                   f"{len(entities)} entities, {len(relationships)} relationships")

    def retrieve_with_graph(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve memories using both vector search and graph traversal

        This is the core GraphRAG innovation:
        1. Extract entities from query
        2. Find related entities in graph
        3. Get memories mentioning those entities
        4. Combine with vector search results
        5. Rerank by graph centrality + vector similarity

        Args:
            query: User query
            top_k: Number of results to return

        Returns:
            List of memories with graph-enhanced ranking
        """
        # Step 1: Vector search (baseline)
        query_embedding = self.embeddings.get_embedding(query)
        vector_results = self.database.search_similar_memories(
            query_embedding,
            top_k=top_k * 2
        )

        # Step 2: Entity extraction from query
        query_entities = self.entity_extractor.extract_entities(query)
        query_concepts = self.entity_extractor.extract_concepts(query)

        logger.info(f"Query entities: {[e['text'] for e in query_entities]}")
        logger.info(f"Query concepts: {query_concepts}")

        # Step 3: Graph traversal
        graph_memory_ids = set()
        for entity in query_entities:
            # Find related entities
            related = self.graph.find_related_entities(
                entity['text'],
                max_depth=2
            )

            # Collect memory IDs from graph
            for rel_entity, rels in related:
                # Extract memory IDs (parse agtype)
                # Add to graph_memory_ids
                pass

        # Step 4: Get graph-based memories
        graph_results = []
        for mem_id in graph_memory_ids:
            memory = self.database.get_memory_by_id(mem_id)
            if memory:
                memory['source'] = 'graph'
                graph_results.append(memory)

        # Step 5: Combine and rerank
        all_results = {}  # Deduplicate by ID

        for result in vector_results:
            result['vector_score'] = result.get('similarity', 0)
            result['graph_score'] = 0
            all_results[result['id']] = result

        for result in graph_results:
            if result['id'] in all_results:
                all_results[result['id']]['graph_score'] = 0.8
            else:
                result['vector_score'] = 0
                result['graph_score'] = 0.8
                all_results[result['id']] = result

        # Final ranking: combine vector + graph scores
        for result in all_results.values():
            result['final_score'] = (
                result['vector_score'] * 0.5 +
                result['graph_score'] * 0.5
            )

        # Sort and return top_k
        ranked_results = sorted(
            all_results.values(),
            key=lambda x: x['final_score'],
            reverse=True
        )

        logger.info(f"GraphRAG retrieved {len(ranked_results)} total memories")
        return ranked_results[:top_k]

    def explain_graph_retrieval(self, memory: Dict, query: str) -> str:
        """
        Explain why memory was retrieved using graph context

        Args:
            memory: Retrieved memory
            query: Original query

        Returns:
            Human-readable explanation
        """
        explanation_parts = []

        if memory.get('graph_score', 0) > 0:
            # Memory was found via graph traversal
            explanation_parts.append(
                "Found via knowledge graph connections"
            )

            # Get entity overlap
            memory_entities = self.entity_extractor.extract_entities(
                memory['content']
            )
            query_entities = self.entity_extractor.extract_entities(query)

            overlap = set([e['text'] for e in memory_entities]) & \
                     set([e['text'] for e in query_entities])

            if overlap:
                explanation_parts.append(
                    f"Shares entities: {', '.join(overlap)}"
                )

        if memory.get('vector_score', 0) > 0.7:
            explanation_parts.append("Semantically similar content")

        return " | ".join(explanation_parts)
```

**Step 5: Integration (Week 4)**

1. **Update `memory_manager.py`:**
```python
from graph_rag import GraphRAG

class DualMemoryManager:
    def __init__(self):
        # ... existing code ...

        # Initialize GraphRAG
        self.graph_rag = GraphRAG(
            entity_extractor=EntityExtractor(),
            graph_manager=KnowledgeGraphManager(DB_CONFIG),
            embedding_manager=self.embedding_manager,
            database=self.database
        )

        self.use_graph_rag = True  # Feature flag

    def store_in_long_term_memory(self, content, metadata=None):
        """Enhanced with graph indexing"""
        # Store in vector database (existing)
        memory_id = self.database.insert_memory(
            content=content,
            embedding=embedding,
            metadata=metadata
        )

        # Index in graph
        if self.use_graph_rag:
            self.graph_rag.index_memory_in_graph(memory_id, content)

        return memory_id

    def retrieve_from_long_term_memory(self, query, top_k=3):
        """Enhanced with GraphRAG"""
        if self.use_graph_rag:
            results = self.graph_rag.retrieve_with_graph(query, top_k)
        else:
            # Fallback to vector-only
            results = self.hybrid_search.search(query, top_k)

        return results
```

2. **Add configuration:**
```python
# config.py
GRAPH_RAG_CONFIG = {
    'enabled': True,
    'graph_backend': 'apache_age',  # or 'neo4j'
    'entity_extraction_model': 'en_core_web_sm',
    'max_graph_depth': 2,  # How far to traverse
    'graph_weight': 0.5,  # Weight in final ranking
    'enable_community_detection': True
}
```

#### Success Criteria

- [ ] Apache AGE installed and configured
- [ ] Entity extraction working (spaCy)
- [ ] Entities and relationships stored in graph
- [ ] Graph traversal retrieves related memories
- [ ] GraphRAG outperforms vector-only RAG in testing
- [ ] Graph visualization available (bonus)
- [ ] Explanation includes graph reasoning

---

### 2.2 Temporal Knowledge Evolution

**Priority:** MEDIUM
**Impact:** Unique feature, research/learning value
**Effort:** 2 weeks

#### Technical Specification

**Goal:** Track how knowledge and understanding evolve over time

**Key Features:**
1. Version control for knowledge
2. Contradiction detection
3. Temporal queries ("What did I think in January vs now?")
4. Skill progression tracking
5. Knowledge timeline visualization

#### Implementation Steps

**Step 1: Temporal Schema (Week 1)**

1. **Extend database:**
```sql
CREATE TABLE IF NOT EXISTS knowledge_versions (
    id SERIAL PRIMARY KEY,
    entity TEXT NOT NULL,  -- What knowledge is about
    version INTEGER NOT NULL,
    content TEXT NOT NULL,
    confidence FLOAT DEFAULT 0.5,
    source_memory_id INTEGER REFERENCES memories(id),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    superseded_at TIMESTAMP,  -- When newer version appeared
    superseded_by INTEGER REFERENCES knowledge_versions(id),
    UNIQUE(entity, version)
);

CREATE TABLE IF NOT EXISTS contradictions (
    id SERIAL PRIMARY KEY,
    entity TEXT NOT NULL,
    version_1 INTEGER REFERENCES knowledge_versions(id),
    version_2 INTEGER REFERENCES knowledge_versions(id),
    contradiction_type TEXT,  -- 'direct', 'partial', 'clarification'
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    resolved BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS skill_progression (
    id SERIAL PRIMARY KEY,
    skill_name TEXT NOT NULL,
    proficiency_level TEXT,  -- 'beginner', 'intermediate', 'advanced', 'expert'
    evidence_memory_id INTEGER REFERENCES memories(id),
    assessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    confidence FLOAT DEFAULT 0.5
);
```

2. **Create `temporal_knowledge.py`:**
```python
"""
Temporal knowledge evolution tracking
"""
import logging
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger('TemporalKnowledge')

class TemporalKnowledgeManager:
    """Track how knowledge evolves over time"""

    def __init__(self, db_manager):
        self.db = db_manager

    def record_knowledge_version(self, entity: str, content: str,
                                 memory_id: int, confidence: float = 0.5):
        """
        Record a new version of knowledge about an entity

        Args:
            entity: What the knowledge is about (e.g., "Python async")
            content: The knowledge content
            memory_id: Source memory
            confidence: How confident (0-1)
        """
        # Get current version number
        current_version = self.db.get_latest_knowledge_version(entity)
        new_version = (current_version or 0) + 1

        # Check for contradictions with previous versions
        if current_version:
            prev_content = self.db.get_knowledge_version_content(
                entity, current_version
            )
            contradiction = self._detect_contradiction(
                prev_content, content
            )

            if contradiction:
                self.db.record_contradiction(
                    entity=entity,
                    version_1=current_version,
                    version_2=new_version,
                    contradiction_type=contradiction['type']
                )
                logger.info(f"Detected {contradiction['type']} contradiction "
                           f"for {entity}")

        # Store new version
        self.db.insert_knowledge_version(
            entity=entity,
            version=new_version,
            content=content,
            source_memory_id=memory_id,
            confidence=confidence
        )

        # Mark previous version as superseded
        if current_version:
            self.db.supersede_knowledge_version(
                entity=entity,
                old_version=current_version,
                new_version=new_version
            )

        logger.info(f"Recorded knowledge version {new_version} for: {entity}")

    def _detect_contradiction(self, old_content: str,
                            new_content: str) -> Optional[Dict]:
        """
        Detect if new knowledge contradicts old knowledge

        Returns:
            None if no contradiction, or dict with type and details
        """
        # Simple keyword-based detection
        negation_words = ['not', 'never', 'no longer', 'incorrect', 'wrong']

        old_lower = old_content.lower()
        new_lower = new_content.lower()

        # Direct contradiction (negation words)
        if any(word in new_lower for word in negation_words):
            # Check if referring to old content
            if any(word in old_lower for word in old_lower.split()[:5]):
                return {
                    'type': 'direct',
                    'reason': 'Negation words detected'
                }

        # Semantic contradiction (would need embeddings)
        old_embedding = self.embedding_manager.get_embedding(old_content)
        new_embedding = self.embedding_manager.get_embedding(new_content)

        similarity = cosine_similarity(old_embedding, new_embedding)

        if similarity < 0.3:  # Very different
            return {
                'type': 'partial',
                'reason': f'Low semantic similarity: {similarity:.2f}'
            }

        return None  # No contradiction

    def get_knowledge_timeline(self, entity: str) -> List[Dict]:
        """
        Get evolution timeline for an entity

        Args:
            entity: Entity to get timeline for

        Returns:
            List of versions in chronological order
        """
        versions = self.db.get_all_knowledge_versions(entity)

        timeline = []
        for version in versions:
            timeline.append({
                'version': version['version'],
                'content': version['content'],
                'timestamp': version['created_at'],
                'confidence': version['confidence'],
                'superseded': version['superseded_at'] is not None
            })

        return timeline

    def query_temporal(self, entity: str, time_period: str) -> Optional[str]:
        """
        Query what was known about entity at a specific time

        Args:
            entity: What to query about
            time_period: e.g., "2024-01", "last month", "6 months ago"

        Returns:
            Knowledge content at that time
        """
        # Parse time_period to datetime
        target_date = self._parse_time_period(time_period)

        # Find version active at that time
        version = self.db.get_knowledge_at_time(entity, target_date)

        if version:
            return version['content']
        return None

    def track_skill_progression(self, skill: str, memory_id: int,
                               content: str):
        """
        Automatically track skill progression from conversations

        Args:
            skill: Skill being discussed
            memory_id: Source memory
            content: Conversation content
        """
        # Assess proficiency level from content
        level = self._assess_proficiency_level(content, skill)

        # Get previous level
        prev_level = self.db.get_latest_skill_level(skill)

        # Store new assessment
        self.db.insert_skill_progression(
            skill_name=skill,
            proficiency_level=level,
            evidence_memory_id=memory_id
        )

        if prev_level and prev_level != level:
            logger.info(f"Skill progression: {skill} "
                       f"{prev_level} -> {level}")

    def _assess_proficiency_level(self, content: str, skill: str) -> str:
        """
        Assess proficiency level from conversation content

        Simple heuristic:
        - Questions/confusion -> beginner
        - Implementation discussion -> intermediate
        - Optimization/architecture -> advanced
        - Teaching/explaining -> expert
        """
        content_lower = content.lower()

        # Expert indicators
        if any(word in content_lower for word in
               ['optimize', 'architecture', 'best practice', 'design pattern']):
            return 'expert'

        # Advanced indicators
        if any(word in content_lower for word in
               ['implement', 'build', 'create', 'develop']):
            return 'advanced'

        # Intermediate indicators
        if any(word in content_lower for word in
               ['understand', 'learn', 'trying']):
            return 'intermediate'

        # Beginner indicators (questions)
        if any(word in content_lower for word in
               ['what is', 'how do', 'confused', 'help']):
            return 'beginner'

        return 'intermediate'  # Default

    def get_skill_journey(self, skill: str) -> List[Dict]:
        """
        Get complete skill progression journey

        Returns:
            Timeline of skill assessments
        """
        journey = self.db.get_skill_progression_history(skill)

        return [
            {
                'level': entry['proficiency_level'],
                'date': entry['assessed_at'],
                'evidence': entry['evidence_memory_id']
            }
            for entry in journey
        ]
```

#### Success Criteria

- [ ] Knowledge versions tracked in database
- [ ] Contradiction detection working
- [ ] Temporal queries return historical knowledge
- [ ] Skill progression automatically tracked
- [ ] Timeline visualization for knowledge evolution
- [ ] UI shows "Then vs Now" comparisons

---

### 2.3 Explainable Retrieval

**Priority:** MEDIUM
**Impact:** Trust and transparency
**Effort:** 1 week

This was partially covered in the learning system. Enhance with:

1. **Retrieval explanation UI** showing:
   - Why each memory was retrieved
   - Score breakdown (vector/graph/importance)
   - Entity matches
   - Graph connections

2. **Confidence scores** for all retrievals

3. **"Similar conversations"** feature showing related past discussions

---

## Phase 3: Ecosystem Integration (4-6 weeks)

### 3.1 Multi-Modal Memory

**Priority:** MEDIUM
**Effort:** 2 weeks

1. **Image embedding with CLIP**
2. **Screenshot storage and search**
3. **Cross-modal retrieval** (text query → image results)
4. **OCR for text in images**

### 3.2 Local Agent Framework Integration

**Priority:** LOW (unless targeting developers)
**Effort:** 2 weeks

1. **REST API** for external access
2. **Agent state persistence**
3. **Tool result caching**
4. **Multi-agent memory sharing**

### 3.3 Specialized Memory Types

**Priority:** LOW
**Effort:** 2 weeks

1. **Project memory:** Per-project knowledge graphs
2. **Personal memory:** Journal, habits, preferences
3. **Professional memory:** Meetings, decisions, work context
4. **Learning memory:** Courses, tutorials, progress tracking

### 3.4 Federated Learning

**Priority:** LOW (Future)
**Effort:** 3 weeks

1. **Anonymized usage patterns**
2. **Collaborative filtering** for memory importance
3. **Privacy-preserving aggregation**

---

## Implementation Timeline

### Month 1
- ✅ Week 1-2: Hybrid Search
- ✅ Week 3-4: Agentic Memory (Phases 1-2)

### Month 2
- ✅ Week 1: Agentic Memory (Phase 3) + Privacy positioning
- ✅ Week 2-4: GraphRAG (Phase 1-2)

### Month 3
- ✅ Week 1-2: GraphRAG (Phase 3-4)
- ✅ Week 3-4: Temporal Knowledge

### Month 4+
- Multi-modal memory
- Agent framework integration
- Specialized memory types
- Polish and documentation

---

## Success Metrics

### Technical Metrics
- **Retrieval Accuracy**: Precision@3 > 80%, Recall@5 > 90%
- **Hallucination Reduction**: < 10% (target: match 90% from research)
- **Query Latency**: < 500ms for hybrid search, < 1s for GraphRAG
- **Memory Efficiency**: Support 100K+ memories without degradation

### User Experience Metrics
- **Memory Usefulness**: 80%+ of retrieved memories rated useful
- **Contradiction Detection**: Find 95%+ of actual contradictions
- **Explanation Clarity**: Users understand retrieval reasoning

### Differentiation Metrics
- **vs OpenClaw**: 5x better semantic search, 10x longer memory
- **vs Cloud LLMs**: 100% privacy, 0% data leakage, infinite context
- **vs Basic RAG**: 3x better accuracy, graph-based reasoning

---

## Risk Mitigation

### Technical Risks

**Risk:** GraphRAG complexity overwhelming
- **Mitigation:** Feature flags, graceful degradation to vector-only
- **Fallback:** Keep vector RAG as backup

**Risk:** Performance degradation with large graphs
- **Mitigation:** Graph pruning, importance-based filtering
- **Monitoring:** Query latency alerts

**Risk:** Apache AGE stability issues
- **Mitigation:** Extensive testing, Neo4j as alternative
- **Backup:** Graph data exportable to other formats

### User Adoption Risks

**Risk:** Too complex for average users
- **Mitigation:** Sane defaults, progressive disclosure
- **UX:** Hide advanced features behind "Expert Mode"

**Risk:** Installation difficulties
- **Mitigation:** Docker container, one-click installers
- **Support:** Comprehensive documentation

---

## Resource Requirements

### Development
- 1 developer, 4 months for Phases 1-2
- Additional developer or 2 more months for Phase 3

### Infrastructure
- PostgreSQL with extensions (AGE, pgvector)
- Python packages (~500MB models)
- Storage: ~1GB per 10K memories

### Testing
- Unit tests for each component
- Integration tests for GraphRAG pipeline
- Performance benchmarks
- User acceptance testing

---

## Next Steps

1. **Immediate (This Week):**
   - Install hybrid search dependencies
   - Create test suite for current RAG
   - Baseline performance measurements

2. **Short Term (This Month):**
   - Implement hybrid search (Section 1.1)
   - Begin agentic memory design (Section 1.2)
   - Draft privacy documentation (Section 1.3)

3. **Medium Term (Next Quarter):**
   - Full GraphRAG implementation
   - Temporal knowledge system
   - Multi-modal support

4. **Long Term (6 months):**
   - Agent framework integration
   - Federated learning research
   - Enterprise features

---

## Conclusion

This implementation plan transforms Funes from an experimental memory system into a production-ready personal knowledge graph platform. The phased approach ensures:

1. **Quick wins** (hybrid search) build momentum
2. **Core differentiators** (GraphRAG, learning) create moat
3. **Polish features** (multi-modal, agents) expand use cases
4. **Privacy-first** positioning resonates with target users

**Target Position:** "The PostgreSQL of personal knowledge - structured, queryable, semantic, eternal."

**Competitive Advantage:** Deep semantic understanding + privacy + knowledge graphs + temporal reasoning = No direct competitor offers all four.
