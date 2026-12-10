
# College FAQ Chatbot using Retrieval-Augmented Generation (RAG)

## Project Overview

The College FAQ Chatbot is an AI-powered question-answering application that provides answers to college-related questions using a predefined FAQ dataset.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from the dataset and generate answers using a locally running Large Language Model.

If the requested information is unavailable in the dataset, the chatbot responds:

"I could not find this information in the provided dataset."

**Note:** The included FAQ dataset contains sample college information for demonstration purposes. It does not represent verified information from a specific institution.

## Features

- Loads and processes FAQ data from a CSV file.
- Cleans missing and duplicate records.
- Generates text embeddings using Sentence Transformers.
- Stores embeddings in a FAISS vector index.
- Retrieves the top 3 relevant FAQ records.
- Generates context-based answers using Ollama.
- Refuses unsupported questions.
- Displays retrieved sources and similarity scores.
- Provides an interactive Streamlit chatbot interface.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Sentence Transformers | Text embeddings |
| FAISS | Similarity search and retrieval |
| Ollama | Local LLM execution |
| Qwen 2.5:3B | Answer generation |
| Streamlit | User interface |
| Requests | Ollama API communication |

## Project Structure

```text
College_FAQ_RAG/
│
├── data/
│   └── college_faq.csv
│
├── screenshots/
│
├── vector_store/
│
├── app.py
├── rag_pipeline.py
├── requirements.txt
├── README.md
└── test_report.md
```

## System Architecture

1. User enters a question.
2. Sentence Transformers converts the question into an embedding.
3. FAISS searches for the top 3 relevant FAQ records.
4. Retrieved records are passed as context to the LLM.
5. Ollama runs Qwen 2.5:3B to generate an answer.
6. The chatbot displays the answer and retrieved sources.
7. If the retrieved information is insufficient, the chatbot returns the predefined refusal message.

## Installation and Setup

### 1. Clone the repository

```bash
git clone git clone https://github.com/NandiniNagisetti/College-FAQ-RAG.git
cd College_FAQ_RAG
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Ollama

Download Ollama from:

https://ollama.com/

### 4. Download the language model

```bash
ollama pull qwen2.5:3b
```

### 5. Run the chatbot

```bash
streamlit run app.py
```

The application will open in your web browser.

## Testing and Evaluation

The chatbot was tested using 10 unique questions, including:

- Questions directly available in the dataset.
- Paraphrased questions.
- Questions requesting unavailable information.

The test results and observed chatbot responses are documented in `test_report.md`.

## Future Enhancements

- Support for PDF and JSON datasets.
- Conversation history management.
- Multiple language model options.
- Improved retrieval evaluation.
- More advanced document chunking and filtering.

## Author

Developed as a Retrieval-Augmented Generation (RAG) project using Python and open-source AI technologies.
