
# RAG Chatbot – Test and Evaluation Report

## 1. Introduction

This report evaluates the College FAQ Chatbot developed using Retrieval-Augmented Generation (RAG).

The chatbot retrieves relevant information from a CSV dataset and generates answers using the Qwen 2.5:3B language model through Ollama.

The evaluation checks answer correctness, retrieval relevance and the chatbot's ability to refuse unsupported questions.

## 2. Testing Environment

- Dataset: college_faq.csv
- Dataset records: 25
- Embedding model: all-MiniLM-L6-v2
- Vector database: FAISS
- Language model: Qwen 2.5:3B
- Interface: Streamlit
- Similarity threshold: 0.35

## 3. Test Cases and Results

| No. | Test Question | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| 1 | What courses are offered? | List the undergraduate courses. | The chatbot listed Computer Science Engineering, Electronics Engineering, Mechanical Engineering, Civil Engineering and Business Administration. | Pass |
| 2 | How do students pay their fees? | Explain the available fee payment methods. | Students can pay through online banking, debit card, credit card or the college fee portal. | Pass |
| 3 | Who is the current principal of the college? | Return the exact refusal message. | I could not find this information in the provided dataset. | Pass |
| 4 | Does the college provide hostel facilities for male and female students? | Confirm separate hostel accommodation. | Yes. Separate hostel accommodation is available for male and female students. | Pass |
| 5 | What is the highest salary package offered during placements? | Return the exact refusal message. | I could not find this information in the provided dataset. | Pass |
| 6 | Can students access digital learning resources? | Explain access to digital learning resources. | Yes. Students can access available digital learning resources through the library. | Pass |
| 7 | How can students apply for scholarships? | Explain the scholarship application process. | Students must submit a scholarship application along with the required supporting documents. | Pass |
| 8 | Is attendance mandatory? | Explain the attendance requirement. | Yes. Students must satisfy the attendance requirements specified in the academic regulations. | Pass |
| 9 | Does the college provide transportation? | Confirm the availability of college transportation. | Yes. College bus transportation is available on selected routes. | Pass |
| 10 | What placement training is provided to students? | List the placement training activities. | Students receive aptitude training, communication skills training, technical preparation and interview practice. | Pass |

## 4. Retrieval Evaluation

The chatbot retrieves the three most relevant records using FAISS.

Two observed retrieval examples:

| User Question | Retrieved Record | Similarity Score |
|---|---|---:|
| What courses are offered? | What undergraduate courses are offered? | 0.6759 |
| Does the college provide hostel facilities for male and female students? | Does the college provide hostel facilities? | 0.8858 |

These scores indicate semantic similarity between the question and retrieved record. They do not represent factual accuracy percentages.

## 5. Evaluation Summary

- Total unique test questions: 10
- Successful expected responses: 10
- Unsupported questions correctly refused: 2
- Observed failures: 0

The chatbot successfully answered the tested questions using information available in the dataset and returned the required refusal message for unsupported questions.

## 6. Conclusion

The evaluation demonstrates that the RAG-based College FAQ Chatbot can retrieve relevant FAQ records, generate answers using retrieved context and refuse questions when the requested information is unavailable.

The project demonstrates the integration of Python, Pandas, Sentence Transformers, FAISS, Ollama and Streamlit in a retrieval-augmented question-answering application.

Note: The dataset contains sample college FAQ information created for demonstration and does not represent verified information from a specific college.
