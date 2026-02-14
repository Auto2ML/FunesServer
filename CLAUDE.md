# CLAUDE.md - AI Assistant Guide for Funes

## Project Overview

**Funes** is an enhanced LLM memory system with a RAG (Retrieval-Augmented Generation) pipeline, inspired by Jorge Luis Borges' short story "Funes the Memorious." The system provides local Large Language Models with persistent memory capabilities and contextually relevant knowledge retrieval.

### Key Capabilities
- **Dual Memory System**: Short-term (in-memory deque) and long-term (PostgreSQL with pgvector)
- **RAG Pipeline**: Document ingestion and semantic search for knowledge augmentation
- **Multi-Backend LLM Support**: Ollama (primary), llama.cpp, HuggingFace
- **Extensible Tool System**: Modular tools for real-time information access
- **Gradio Web Interface**: User-friendly chat interface with memory management

### Important Context
- Most code was written by Claude (Sonnet 3.5, 3.7, Opus 4) under supervision
- This is experimental/educational code - expect bugs and work-in-progress features
- The project is actively maintained and evolving

## Tech Stack

### Core Technologies
- **Python 3**: Primary language
- **PostgreSQL + pgvector**: Vector database for semantic search
- **Gradio**: Web interface framework
- **Ollama**: Primary LLM backend

### Key Dependencies
```
gradio                  # Web interface
sentence-transformers   # Embedding generation
psycopg2               # PostgreSQL driver
ollama                 # LLM backend API
docling                # Document conversion
transformers           # HuggingFace support
torch                  # Deep learning framework
llama-cpp-python       # llama.cpp backend support
requests               # HTTP client
openai                 # OpenAI-compatible API
PyPDF2                 # PDF processing
beautifulsoup4         # HTML parsing
```

## Architecture

### Component Hierarchy
```
funes.py (Entry Point)
    └── interface.py (Gradio UI)
        └── memory_manager.py (Core Orchestrator)
            ├── database.py (Persistence Layer)
            ├── llm_handler.py (LLM Communication)
            ├── rag_system.py (Document Processing)
            ├── llm_utilities.py (Tool Selection Logic)
            └── tools/ (External Functions)
                ├── __init__.py (Auto-discovery & Registration)
                ├── generic_tool.py (Base Class)
                ├── datetime_tool.py
                └── weather_tool.py
```

### Key Components

#### 1. `funes.py` - Main Entry Point
- Initializes logging configuration
- Launches Gradio interface
- Entry point for the entire application

#### 2. `interface.py` - Gradio Web Interface
- **Chat Tab**: Main conversation interface
- **Memory Insights**: Shows relevant memories used in responses
- **Memory Management Tab**:
  - Document upload for RAG ingestion
  - Clear all memories
  - Delete memories by source
- **Tools Tab**: Lists available tools and usage
- **About Tab**: Project overview

#### 3. `memory_manager.py` - Core Memory Logic
**Classes:**
- `EmbeddingManager`: Generates vector embeddings using sentence-transformers
- `DualMemoryManager`: Orchestrates short-term and long-term memory

**Key Responsibilities:**
- Short-term memory management (deque with TTL)
- Long-term memory storage and retrieval
- Context building for LLM prompts
- Tool detection and selection (vector-based + keyword fallback)
- Conversation processing and storage

#### 4. `llm_handler.py` - LLM Communication
- Formats conversation history and context
- Handles tool calls and execution
- Manages LLM response generation
- Currently supports Ollama backend

#### 5. `database.py` - Persistence Layer
**Tables:**
- `memories`: Stores conversation history and documents as vector embeddings
- `tools_embeddings`: Stores tool descriptions for vector-based tool selection

**Key Operations:**
- Insert/retrieve/delete memories
- Vector similarity search using pgvector
- Tool embedding storage and retrieval

#### 6. `rag_system.py` - Document Processing
- Converts documents (PDF, DOCX, TXT) to text using docling
- Chunks text for embedding
- Generates embeddings for each chunk
- Stores chunks in long-term memory

#### 7. `llm_utilities.py` - Tool Selection Logic
**Two-tiered approach:**
1. **Vector-based selection** (primary): Uses embedding similarity (threshold: 0.6)
2. **Keyword-based selection** (fallback): Regex patterns for information-seeking queries

#### 8. `tools/` - Extensible Tool System
**Architecture:**
- `generic_tool.py`: Abstract base class defining tool interface
- Auto-discovery: `__init__.py` scans directory and registers all tools
- Tools inherit from `GenericTool` and implement:
  - `name`: Unique identifier
  - `description`: Purpose and functionality
  - `parameters`: JSON Schema for inputs
  - `execute(**kwargs)`: Implementation logic
  - `store_in_memory` (optional): Whether to persist results

#### 9. `config.py` - Centralized Configuration
**Key Settings:**
```python
LLM_CONFIG = {
    'model_name': 'llama3.2:latest',
    'backend_type': 'ollama',
    'system_prompt': "...",
    'tool_use_prompt': "...",
    'vector_tool_selection': True
}

EMBEDDING_CONFIG = {
    'model_name': 'all-MiniLM-L6-v2'
}

MEMORY_CONFIG = {
    'short_term_capacity': 10,
    'short_term_ttl_minutes': 30,
    'default_top_k': 3
}

DB_CONFIG = {
    'dbname': 'funes',
    'user': 'llm',
    'password': 'llm',
    'host': 'localhost'
}

LOGGING_CONFIG = {
    'level': 'DEBUG',
    'format': '%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    'enable': True
}
```

## Directory Structure

```
FunesServer/
├── .github/
│   └── instructions/
│       └── general-instructions.instructions.md
├── tools/
│   ├── __init__.py              # Auto-discovery and registration
│   ├── generic_tool.py          # Base class for all tools
│   ├── datetime_tool.py         # Current date/time
│   └── weather_tool.py          # Weather information
├── config.py                    # All configuration settings
├── database.py                  # PostgreSQL/pgvector interface
├── funes.py                     # Main entry point
├── interface.py                 # Gradio web UI
├── llm_handler.py              # LLM backend communication
├── llm_utilities.py            # Tool selection logic
├── memory_manager.py           # Core memory orchestration
├── rag_system.py               # Document processing pipeline
├── requirements.txt            # Python dependencies
├── install.sh                  # Automated installation script
├── run_funes.sh               # Launch script
├── README.md                   # User-facing documentation
├── TOOL_SELECTION_LOGIC.md    # Detailed tool selection docs
└── codebase_report.md         # Architectural overview
```

## Development Workflows

### Adding a New Tool

1. **Create tool file**: `tools/my_new_tool.py`
2. **Import base class**: `from .generic_tool import GenericTool`
3. **Implement required methods**:
```python
from .generic_tool import GenericTool
import logging

logger = logging.getLogger('MyNewTool')

class MyNewTool(GenericTool):
    @property
    def name(self) -> str:
        return "my_new_tool"

    @property
    def description(self) -> str:
        return "Description of what this tool does"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "param1": {
                    "type": "string",
                    "description": "First parameter"
                }
            },
            "required": ["param1"]
        }

    @property
    def store_in_memory(self) -> bool:
        return False  # True if results should persist

    def execute(self, param1: str, **kwargs) -> str:
        try:
            # Implementation logic
            result = f"Processed: {param1}"
            return result
        except Exception as e:
            logger.error(f"Error in MyNewTool: {str(e)}")
            return f"Error: {str(e)}"
```
4. **No registration needed**: Auto-discovery handles it
5. **Restart application**: Tools are loaded at startup

### Modifying LLM Configuration

1. Edit `config.py`
2. Modify `LLM_CONFIG` dictionary
3. For backend changes:
   - `'ollama'`: Use Ollama models
   - `'llamacpp'`: Use GGUF model files
   - `'huggingface'`: Use HuggingFace models
4. Restart application

### Database Schema Changes

1. Modify schema in `database.py` `__init__` method
2. Either:
   - Drop and recreate database (loses data)
   - Write migration SQL and apply manually
3. Current tables:
   - `memories(id, content, embedding, metadata, timestamp)`
   - `tools_embeddings(tool_name, description, embedding, timestamp)`

### Debugging Tool Selection

**If tools aren't being called:**
1. Check logs for tool selection decisions
2. Test vector similarity: Adjust threshold in `memory_manager.py`
3. Verify tool embeddings in database: `SELECT * FROM tools_embeddings;`
4. Check keyword patterns in `llm_utilities.py`
5. Review tool descriptions for clarity

**If wrong tools are called:**
1. Improve tool descriptions to be more specific
2. Adjust vector similarity threshold (default: 0.6)
3. Add negative matching patterns

## Key Conventions and Patterns

### Logging
- Every module uses its own logger: `logger = logging.getLogger('ModuleName')`
- Log levels: DEBUG, INFO, WARNING, ERROR
- Configured centrally in `config.py`
- Include timestamps and module names

### Error Handling
- Always use try-except blocks in tool execution
- Return error messages as strings, don't raise exceptions
- Log errors before returning error messages
- Continue operation even if non-critical components fail

### Memory Storage
- Short-term: Recent conversation context (deque)
- Long-term: All conversations + documents (PostgreSQL)
- Tool responses: Only stored if `store_in_memory = True`
- Metadata includes: timestamp, source, context_type

### Tool Selection Flow
```
1. User Query
   ↓
2. Vector-based Detection (threshold: 0.6)
   ↓
3. Tool Found? → Yes → Execute Tool
   ↓ No
4. Keyword-based Fallback
   ↓
5. Tool Found? → Yes → Execute Tool
   ↓ No
6. Use RAG + LLM Knowledge (no tools)
```

### Code Style
- Meaningful variable and function names
- Keep functions short and focused
- Comments for complex logic
- Consistent indentation (4 spaces)
- Type hints where helpful

## Common Tasks

### Running the Application
```bash
# Activate virtual environment (if using one)
source funes-env/bin/activate

# Run with launcher script
./run_funes.sh

# Or run directly
python funes.py
```
Access at: `http://localhost:7860`

### Clearing All Memories
```bash
# Via Gradio UI: Memory Management tab → Clear All Memories

# Or via PostgreSQL:
psql -U llm -d funes
DELETE FROM memories;
```

### Checking Tool Registrations
```python
# In Python REPL:
from tools import get_all_tools, list_tools

# Get tool names
print(get_all_tools())

# Get full tool definitions
print(list_tools())
```

### Querying Memory Database
```sql
-- Connect to database
psql -U llm -d funes

-- View recent memories
SELECT id, content, metadata, timestamp
FROM memories
ORDER BY timestamp DESC
LIMIT 10;

-- View tool embeddings
SELECT tool_name, description, timestamp
FROM tools_embeddings;

-- Search by similarity (example)
SELECT content, 1 - (embedding <=> '[0.1, 0.2, ...]'::vector) AS similarity
FROM memories
ORDER BY similarity DESC
LIMIT 5;
```

### Changing Embedding Model
1. Edit `config.py`: `EMBEDDING_CONFIG['model_name'] = 'new-model-name'`
2. Clear existing embeddings (they won't match dimensions):
```sql
DELETE FROM memories;
DELETE FROM tools_embeddings;
```
3. Restart application

### Installing New Dependencies
```bash
# Activate virtual environment
source funes-env/bin/activate

# Install package
pip install package-name

# Update requirements.txt
pip freeze > requirements.txt
```

## Important Notes and Gotchas

### Tool Selection Issues
- **Over-broad matching**: Location-based queries may incorrectly trigger weather tool
- **Known issue**: "How many people live in Moscow?" incorrectly matches weather tool
- **Solution**: Improve tool descriptions, adjust thresholds, add negative patterns

### Model Behavior
- If model "talks to itself" or duplicates context:
  - Clear conversation history
  - Check system prompt in `config.py`
  - Verify model is properly installed
  - Try recommended models: llama3.2:latest

### Database Connection
- PostgreSQL must be running: `sudo systemctl status postgresql`
- pgvector extension must be installed: `CREATE EXTENSION vector;`
- Credentials in `config.py` must match PostgreSQL user

### Memory Persistence
- Short-term memory is lost on restart
- Long-term memory persists in database
- Tool results only stored if `store_in_memory = True`

### LLM Backend Requirements
- **Ollama**: Must be running (`ollama serve`)
- **llama.cpp**: Requires GGUF model file path
- **HuggingFace**: Requires internet or local model cache

### Performance Considerations
- Embedding generation can be slow for large documents
- Vector similarity search scales with database size
- Consider chunking large documents (already implemented in RAG)

### File Paths
- Use absolute paths for model files
- Check current working directory assumptions
- Database config uses localhost by default

## Testing and Verification

### Manual Testing Checklist
1. **Basic Chat**: Send simple query, verify response
2. **Tool Usage**: Ask "What time is it?" (should use datetime tool)
3. **Memory Retrieval**: Reference previous conversation, verify context
4. **Document Upload**: Upload PDF/DOCX, verify ingestion
5. **Memory Management**: Clear memories, verify deletion

### Checking Logs
```bash
# If logging to file (set in LOGGING_CONFIG)
tail -f /path/to/logfile

# If logging to console
# Watch terminal where funes.py is running
```

### Verifying Tool Embeddings
```python
# After startup, check logs for:
# "Stored embedding for tool: <tool_name>"
# "Tool embeddings stored in database successfully"
```

## Deployment Considerations

### Prerequisites
- Linux-based system (Ubuntu/Debian recommended)
- Sudo privileges
- PostgreSQL 12+ with pgvector
- Python 3.8+
- Sufficient RAM for embedding models (2GB+ recommended)
- Sufficient storage for vector database

### Installation
Use provided `install.sh` script for automated setup:
```bash
chmod +x install.sh
./install.sh
```

This handles:
- System dependencies
- PostgreSQL + pgvector setup
- Python virtual environment
- LLM backend installation
- Model downloads

### Environment Variables
Optional `.env` file support:
```
DATABASE_URL=postgresql://llm:llm@localhost:5432/funes
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=llm
POSTGRES_PASSWORD=llm
POSTGRES_DB=funes
OLLAMA_HOST=localhost
OLLAMA_PORT=11434
```

## AI Assistant Guidelines

### When Making Changes
1. **Always read files before editing**: Understand existing implementation
2. **Ask before major changes**: User may have specific preferences
3. **Focus on requested changes**: Don't refactor unrelated code
4. **Test after changes**: Verify functionality still works
5. **Update documentation**: If behavior changes, update CLAUDE.md

### When Debugging Issues
1. **Check logs first**: Most issues are logged
2. **Verify configuration**: Review `config.py` settings
3. **Test components separately**: Isolate database, LLM, embeddings
4. **Check database state**: Query tables to verify data
5. **Review recent changes**: Use git history

### When Adding Features
1. **Understand architecture**: Review this document and code
2. **Follow existing patterns**: Match coding style and structure
3. **Use logging**: Add appropriate log messages
4. **Handle errors gracefully**: Don't crash the application
5. **Update documentation**: Reflect changes in relevant docs

### Code Modification Priorities
1. **Bug fixes**: Fix broken functionality
2. **Performance**: Optimize slow operations
3. **Features**: Add requested capabilities
4. **Refactoring**: Only when explicitly requested
5. **Documentation**: Keep docs in sync with code

### Communication Style
- Explain what you're doing before making changes
- Report issues clearly with relevant context
- Suggest alternatives when appropriate
- Ask questions when requirements are unclear

## Additional Resources

### Documentation Files
- `README.md`: User-facing setup and usage guide
- `TOOL_SELECTION_LOGIC.md`: Detailed tool selection mechanisms
- `codebase_report.md`: Architectural overview
- `.github/instructions/general-instructions.instructions.md`: Development guidelines

### External Links
- **Ollama**: https://ollama.ai/
- **pgvector**: https://github.com/pgvector/pgvector
- **Gradio**: https://www.gradio.app/
- **sentence-transformers**: https://www.sbert.net/

### Getting Help
- Check existing documentation first
- Review logs for error messages
- Inspect database state
- Test components in isolation
- Ask user for clarification when needed

---

**Last Updated**: 2026-02-14
**Maintained By**: AUTO2ML - J. Rodriguez Martino
**License**: MIT (See README.md)
