# Agentic AI , Generative AI , Computer Vision , Machine Learning Projects by Manjunath Vaddulapuram

A collection of hands-on projects in Machine Learning, Deep Learning, NLP, Computer Vision, Generative AI and Agentic AI. Most projects are built in Python, exported from Google Colab, and come with a Gradio or Streamlit interface.

**Terms used below:** *Modules* are Python standard-library modules. *Libraries & packages* are third-party pip packages. *Frameworks* are application, UI, ML and agent frameworks. *Tools & platforms* are services, APIs and environments.

## Projects at a glance

| # | Project | One-line description (with tech) |
|---|---------|----------------------------------|
| 1 | [LLM Guardrails](#1-llm-guardrails) | FastAPI app that checks prompts and LLM responses for harmful keywords, prompt injection and leaked secrets, using Pydantic, the OpenAI SDK and Vercel AI Gateway. |

| 2 | [RAG PDF Assistant](#2-rag-pdf-assistant) | Answers questions from an uploaded PDF using LangChain, OpenAI embeddings and a FAISS vector store, with a Gradio UI. |

| 3 | [Multi-Agent System](#3-multi-agent-system-autogen) | Teams of AutoGen agents that discuss and solve tasks in a Streamlit chat app, powered by NVIDIA NIM models. |

| 4 | [Chatbot with LLMOps](#4-chatbot-with-llmops-langsmith) | Gemini chatbot built with LangChain and Gradio, with every call traced and monitored in LangSmith. |

| 5 | [Image Classification (Binary)](#5-image-classification-binary-cnn) | CNN built with TensorFlow/Keras that classifies images into two classes, with OpenCV and a Gradio demo. |

| 6 | [Next Word Prediction](#6-next-word-prediction-lstm) | LSTM in TensorFlow/Keras trained on NLTK Gutenberg books to predict the next word, with Gradio. |

| 7 | [Customer Feedback Analysis](#7-customer-feedback-analysis) | Restaurant review sentiment classifier using NLTK preprocessing, CountVectorizer and Logistic Regression (scikit-learn). |

| 8 | [Customer Segmentation](#8-customer-segmentation-k-means) | K-Means clustering of mall customers with the elbow method, using scikit-learn, pandas and Matplotlib. |

| 9 | [Sales Forecasting](#9-sales-forecasting-linear-regression) | Monthly sales forecast with Linear Regression on trend and seasonal features (scikit-learn, pandas, kagglehub). |

| 10 | [Business Automation with Ollama](#10-business-automation-with-ollama) | Employee performance analyser that combines a Random Forest risk model with a local Llama model served by Ollama. |

| 11 | [Text Summarization](#11-text-summarization) | Extractive summarizer that scores sentences by word frequency using spaCy, with a Gradio UI. |

| 12 | [Web Scraping](#12-web-scraping-books-website) | Scrapes book titles, prices and ratings from books.toscrape.com with Beautiful Soup and Requests, then charts them. |

| 13 | [Image Segmentation (YOLO)](#13-image-segmentation-yolo) | Segments and labels objects in images with Ultralytics YOLOv8-seg through a Gradio app. |

| 14 | [Profit/Loss Classification](#14-profitloss-classification-and-loss-prevention) | Random Forest classifier that predicts loss-making orders and shows where losses come from (scikit-learn, pandas). |

| 15 | [Agentic AI Frameworks](#agentic-ai-frameworks-explored) | Small agents built with AutoGen, Phidata, LangChain Agents and smolagents. |

---

## 1. LLM Guardrails

**Folder:** `LLM Guardrials/`
**Description:** A FastAPI service that screens each prompt (blocked keywords, prompt-injection patterns) before it reaches the model and checks each reply (empty output, leaked keys or passwords) before returning it.

- **Modules:** `re`, `os`
- **Libraries & packages:** OpenAI Python SDK (OpenAI-compatible client), Pydantic, python-dotenv, Jinja2, Uvicorn
- **Frameworks:** FastAPI
- **Tools & platforms:** Vercel AI Gateway

## 2. RAG PDF Assistant

**Folder:** `RAG/`
**Description:** Upload a PDF, split it into chunks, embed them with `text-embedding-3-small`, store them in FAISS, and answer questions with `gpt-4o-mini` through a LangChain RetrievalQA chain.

- **Modules:** `os`
- **Libraries & packages:** LangChain (core, community, classic, openai, text-splitters), pypdf, faiss-cpu, OpenAI API client
- **Frameworks:** LangChain, Gradio
- **Tools & platforms:** OpenAI API, FAISS vector store

## 3. Multi-Agent System (AutoGen)

**Folder:** `Agentic_AI_Frameworks/Autogen/`
**Description:** Several AutoGen agents (for example school and office coordinators) collaborate in a round-robin team until a termination phrase is reached, with responses streamed into a Streamlit chat; one app also analyses images with a vision model.

- **Modules:** `asyncio`, `os`, `pathlib`, `typing`, `base64`, `io`
- **Libraries & packages:** autogen-agentchat, autogen-ext (OpenAI client), python-dotenv, Pillow, Requests
- **Frameworks:** AutoGen (0.4+), Streamlit
- **Tools & platforms:** NVIDIA NIM API

## 4. Chatbot with LLMOps (LangSmith)

**Folder:** `Lang Smith/`
**Description:** A Gemini chatbot built from a LangChain prompt template and output parser, served through Gradio, with tracing enabled so every run is logged in LangSmith.

- **Modules:** `os`, `getpass`
- **Libraries & packages:** langchain-core, langchain-google-genai, langsmith
- **Frameworks:** LangChain, Gradio
- **Tools & platforms:** LangSmith, Google Gemini API, Google Colab

## 5. Image Classification (Binary CNN)

**Folder:** `Image_Classification(Binary)/`
**Description:** A three-block convolutional neural network (Conv2D and MaxPooling, then a sigmoid output) trained on a folder-based image dataset to classify images into two classes.

- **Modules:** `os`
- **Libraries & packages:** TensorFlow, Keras (ImageDataGenerator), OpenCV, NumPy, Matplotlib, Pillow
- **Frameworks:** TensorFlow/Keras, Gradio
- **Tools & platforms:** Google Colab, Google Drive

## 6. Next Word Prediction (LSTM)

**Folder:** `Next_Word_Prediction_Model (LSTM)/`
**Description:** An LSTM language model trained on NLTK Gutenberg books (Alice in Wonderland, Moby Dick, Emma, Hamlet, King James Bible) that predicts the next word from the previous five.

- **Modules:** `re`
- **Libraries & packages:** NLTK, NumPy, TensorFlow/Keras
- **Frameworks:** TensorFlow/Keras, Gradio
- **Tools & platforms:** Google Colab, NLTK Gutenberg corpus

## 7. Customer Feedback Analysis

**Folder:** `customer feedback analysis/`
**Description:** Classifies restaurant reviews as positive or negative after regex cleaning, stop-word removal, Porter stemming and bag-of-words vectorisation, then reports accuracy and a confusion matrix.

- **Modules:** `re`, `io`, `os`
- **Libraries & packages:** NLTK, scikit-learn (CountVectorizer, Logistic Regression), pandas, NumPy, Matplotlib, Pillow
- **Frameworks:** Gradio
- **Tools & platforms:** Restaurant_Reviews.tsv dataset

## 8. Customer Segmentation (K-Means)

**Folder:** `Customer Segmentation (K-Means)/`
**Description:** Groups mall customers by annual income and spending score, using the elbow method to choose the number of clusters and plotting the resulting segments.

- **Libraries & packages:** scikit-learn (KMeans), pandas, Matplotlib
- **Frameworks:** Gradio
- **Tools & platforms:** Google Colab, Mall_Customers.csv dataset

## 9. Sales Forecasting (Linear Regression)

**Folder:** `Sales Prediction (Linear Regression)/`
**Description:** Aggregates Superstore orders into monthly sales, fits Linear Regression on trend and month-of-year features, tests on the last 12 months (MAE, RMSE, R²), and forecasts future months.

- **Modules:** `os`
- **Libraries & packages:** scikit-learn, pandas, NumPy, Matplotlib, kagglehub
- **Frameworks:** Gradio
- **Tools & platforms:** Kaggle (Superstore Sales dataset), Google Colab

## 10. Business Automation with Ollama

**Folder:** `Ollama for Bussiness/`
**Description:** An employee performance analyser that scores attrition risk with a Random Forest (leaving out sensitive attributes such as age and gender) and uses a local Llama 3.2 model served by Ollama to write insights for HR.

- **Modules:** `glob`, `shutil`, `subprocess`, `time`
- **Libraries & packages:** ollama (Python client), scikit-learn, pandas, NumPy, Matplotlib, kagglehub
- **Frameworks:** Gradio
- **Tools & platforms:** Ollama (local LLM), Kaggle (IBM HR Analytics dataset), Google Colab (T4 GPU)

## 11. Text Summarization

**Folder:** `Text Summarization/`
**Description:** An extractive summarizer that scores sentences by normalised word frequency with spaCy, keeps the top sentences in their original order (adjustable ratio), and shows token statistics.

- **Modules:** `collections` (Counter), `heapq`
- **Libraries & packages:** spaCy (`en_core_web_sm`)
- **Frameworks:** Gradio

## 12. Web Scraping (Books Website)

**Folder:** `Web Scaping (Books Website)/`
**Description:** Scrapes book titles, prices and star ratings across the paginated practice site books.toscrape.com, cleans them into a table, and charts the results.

- **Modules:** `re`, `time`, `urllib.parse`
- **Libraries & packages:** Beautiful Soup, Requests, pandas, Matplotlib
- **Frameworks:** Gradio

## 13. Image Segmentation (YOLO)

**Folder:** `Image Segmentation (YOLO)/`
**Description:** Upload an image and segment and label the objects in it with Ultralytics YOLOv8-seg (nano, small or medium), with confidence and bounding-box controls and a table of detections.

- **Libraries & packages:** Ultralytics, pandas
- **Frameworks:** Gradio
- **Tools & platforms:** Google Colab, YOLOv8-seg pretrained weights

## 14. Profit/Loss Classification and Loss Prevention

**Folder:** `Bussiness (P or F) (Random Forest to prevent loss)/`
**Description:** Predicts whether a Superstore order will make a loss using a Random Forest pipeline (one-hot encoding, order-grouped train/test split), reports accuracy, precision and recall, and shows which categories and discounts drive the losses.

- **Modules:** `glob`
- **Libraries & packages:** scikit-learn, pandas, NumPy, Matplotlib, kagglehub
- **Frameworks:** Gradio
- **Tools & platforms:** Kaggle (Superstore dataset), Google Colab

---

## Agentic AI Frameworks explored

**Folder:** `Agentic_AI_Frameworks/`

| Framework | What was built | Tech used |
|-----------|----------------|-----------|
| **AutoGen** | Multi-agent teams and an image-analysis app (see project 3) | autogen-agentchat, Streamlit, NVIDIA NIM |
| **Phidata** | Finance agents that use stock data, and a multi-agent cricket assistant for live match, player stats and news | phidata, YFinance and DuckDuckGo tools, Streamlit, Groq, OpenRouter |
| **LangChain Agents** | A pandas DataFrame agent that answers questions about a dataset with Gemini | LangChain Experimental, langchain-google-genai, pandas, Gemini API |
| **smolagents** | Code agents that search the web and write machine learning code for a dataset | smolagents, LiteLLM, DuckDuckGo search tool, google-generativeai, Gradio |

---

## Setup notes

- Install the packages listed under each project with `pip install <package>`. Most scripts are Google Colab exports and also include a `!pip install` line at the top.


## About

Built by **Manjunath Vaddulapuram**. B.E. in Computer Science and Engineering, MVSR Engineering College. Certified in Generative AI and Agentic AI with Python (Naresh IT).
