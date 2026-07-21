# RAG Document API

API FastAPI para enviar PDFs e fazer perguntas respondidas com base nos trechos recuperados, incluindo as fontes. Serve como base para chat interno de conhecimento, Q&A sobre contratos e suporte sobre documentação técnica.

## Pipeline

```mermaid
flowchart LR
  A[PDF] --> B[Extração de texto]
  B --> C[Chunking com overlap]
  C --> D[Embeddings locais]
  D --> E[Index persistido]
  Q[Pergunta] --> F[Busca top-k]
  E --> F
  F --> G[Gerador extrativo ou OpenAI]
  G --> H[Resposta + fontes]
```

## Executar localmente

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn app.main:app --reload
```

No ambiente local, o projeto funciona sem credenciais: se os extras de produção não estiverem instalados, usa embeddings hash e índice JSON em `data/index.json`. O Docker instala `sentence-transformers` e ChromaDB, usando `all-MiniLM-L6-v2` e persistência em `/app/data`. Para geração com OpenAI, defina `OPENAI_API_KEY`.

## Docker

```bash
docker compose up --build
```

## Endpoints

### `POST /documents`

```bash
curl -F "file=@manual.pdf" http://localhost:8000/documents
```

```json
{"document_id":"uuid","filename":"manual.pdf","pages":4,"chunks":9}
```

### `POST /ask`

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Qual é o prazo do contrato?","top_k":5}'
```

Retorna `answer` e uma lista `sources` com arquivo, página, trecho e score de relevância. O `top_k` controla quantos trechos chegam ao gerador: valores maiores aumentam cobertura, mas podem adicionar ruído.

### `GET /ask/stream`

```bash
curl "http://localhost:8000/ask/stream?question=Qual%20%C3%A9%20o%20prazo%3F&top_k=5"
```

Envia a resposta em partes de texto. Com `OPENAI_API_KEY`, os chunks vêm diretamente do streaming da OpenAI; sem ela, o fallback extrativo também é enviado progressivamente.

### `GET /health`

```json
{"status":"ok","chunks":9}
```

## Decisões técnicas

O chunking usa até 800 palavras com sobreposição de 120 para preservar contexto entre limites. O backend de produção usa `sentence-transformers` com `all-MiniLM-L6-v2` e ChromaDB persistido. O backend hash/JSON permanece disponível como fallback para desenvolvimento offline (`VECTOR_BACKEND=json`). As fontes são construídas a partir do documento e da página associados a cada chunk recuperado. PDFs escaneados exigem uma etapa OCR, que não faz parte desta versão.

## Testes e qualidade

```bash
pytest
ruff check .
black --check .
mypy app
```
