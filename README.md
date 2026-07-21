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

O índice fica em `data/index.json`. A implementação padrão usa embeddings locais determinísticos, adequada para desenvolvimento sem credenciais. Para geração com OpenAI, instale `pip install -e ".[llm]"` e defina `OPENAI_API_KEY`.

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

Envia a resposta em partes de texto. Para uma integração que precisa de eventos estruturados, o endpoint pode ser adaptado para SSE.

### `GET /health`

```json
{"status":"ok","chunks":9}
```

## Decisões técnicas

O chunking usa até 800 palavras com sobreposição de 120 para preservar contexto entre limites. O modo padrão usa vetores hash locais para manter o projeto pequeno e offline; em produção, substitua `embed` por `sentence-transformers`, uma API de embeddings ou pgvector. As fontes são construídas a partir do documento e da página associados a cada chunk recuperado. PDFs escaneados exigem uma etapa OCR, que não faz parte desta versão.

## Testes e qualidade

```bash
pytest
ruff check .
black --check .
mypy app
```
