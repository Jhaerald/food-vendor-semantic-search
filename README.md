# Food Vendor FAQ Search: Semantic vs Keyword

A small, beginner-friendly project that compares **semantic search** (Word2Vec + ChromaDB) with plain **keyword search** on a food vendor's FAQ list. It shows how a chatbot can understand everyday phrasing like *"i am starving what can i eat"* even when the customer's words don't match the FAQ text.

Everything lives in one notebook: `food_ven_sem.ipynb`.

## What the project does

1. **Builds a tiny knowledge base**: 10 FAQs for a Lagos-style food vendor (menu, price of jollof rice, delivery to Lekki, opening and closing hours, payment by transfer, bulk orders, location, food quality).
2. **Trains a Word2Vec model** on the FAQs plus 8 "background" sentences of everyday talk (e.g. *"i am starving and my tummy is rumbling"*). The background sentences teach the model synonyms and slang. They are used for training only and are never stored as answers.
3. **Turns each FAQ into one vector** by averaging its word vectors.
4. **Stores only the FAQs in ChromaDB** using cosine distance, so customers can never receive a background sentence as an answer.
5. **Runs two searches side by side** on 4 test questions and compares the results:
   - Semantic search: embeds the question and asks ChromaDB for the closest FAQ.
   - Keyword search: counts shared non-stopwords between the question and each FAQ.
6. **Bonus: adds a distance threshold** so out-of-scope questions (e.g. *"how do i fix my car engine"*) return *"I'm not sure, please contact support"* instead of a wrong answer.

## Project structure

| Step | Description |
|------|-------------|
| Setup | Imports `numpy`, `chromadb`, `gensim`, and prints library versions |
| Task 1 | Creates the 10 FAQs and 8 background sentences |
| Task 2A | Trains Word2Vec (50 dimensions, window 3, skip-gram, 200 epochs, seed 42) |
| Task 2B | `get_sentence_vector()` averages word vectors into one sentence vector |
| Task 2C | Creates a persistent ChromaDB collection (`food_vendor_faqs`) and stores the FAQ vectors |
| Task 3A | Defines 4 test questions with expected FAQ ids |
| Task 3B | `semantic_search()` queries ChromaDB for the nearest FAQ |
| Task 3C | `keyword_search()` plus a comparison table of both methods |
| Bonus 1 | Measures distances for good vs out-of-scope questions |
| Bonus 2 | `smart_search()` applies `DISTANCE_LIMIT = 0.50` to reject poor matches |
| Reflect | Written conclusions on what worked and what to improve |

## Test questions

| Question | Expected FAQ | Purpose |
|----------|--------------|---------|
| i am starving what can i eat | faq1 | No shared keywords with the FAQ; semantic should win |
| i have a party and need plenty food for many guests | faq8 | Synonyms only (party/plenty/guests vs order/fifty/people); semantic should win |
| how much is jollof rice | faq2 | Shared words; both methods should work |
| what time do you close | faq6 | Exact match; keyword should win easily |

## Requirements

- Python 3.9+
- [`gensim`](https://radimrehurek.com/gensim/)
- [`chromadb`](https://www.trychroma.com/)
- `numpy`
- Jupyter Notebook or JupyterLab

## Getting started

```bash
# 1. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install numpy gensim chromadb jupyter

# 3. Launch the notebook
jupyter notebook food_ven_sem.ipynb
```

Run the cells from top to bottom. The notebook creates a local `chroma_food_db/` folder to persist the vector database. Re-running the storage cell clears the old collection first, so you won't get duplicate entries.

## Key findings (from the notebook's reflection)

- **Semantic search wins on everyday phrasing.** It matched *"i am starving what can i eat"* and the party question to the right FAQs even without shared keywords, because Word2Vec learned from the background sentences that words like *starving* and *food* are related.
- **Keyword search is just as good on exact matches**, such as *"what time do you close"*, but fails when the customer uses different words from the FAQ.
- **Semantic search always returns something.** For out-of-scope questions it still returns the nearest FAQ, only with a larger distance (around 0.71 in the author's run). A distance threshold fixes this.

## Ideas for improvement

- Add more FAQs and more background sentences to cover more slang and local phrasing (e.g. *"abeg"*, *"sharp sharp"*).
- Tune `DISTANCE_LIMIT` using the gap between good and bad question distances.
- Return the top-N matches instead of only the best one.
- Compare against a pre-trained embedding model (e.g. sentence-transformers) rather than training Word2Vec on a tiny corpus.

## Notes

- The Word2Vec model is trained on a very small corpus, so results are for learning and demonstration, not production use.
- Distances are cosine distances: `0` means identical and values closer to `1` mean very different.
- A fixed random seed (`seed=42`) and a single worker keep training reproducible.