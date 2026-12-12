# AI Assistant on The Book of Government

An AI assistant based on The Book of Government, or, Rules for Kings (Siyāsat-nāma).

**Portfolio Project**

### The Book of Government

The Book of Government is an eleventh-century Persian book written by Nizam al-Mulk, a vizier of the Seljuk dynasty. He played an important role in establishing Persian forms of Islamic government and administration that would influence the region for centuries.

Written as practical advice for rulers, the book discusses how a king should govern, maintain order, administer his territory, and deal with his subjects. It was commissioned by a Seljuk ruler and presented to the royal court.

[Wikipedia - Siyāsat-nāma](https://en.wikipedia.org/wiki/Siyasatnama)

## Getting Started

### Prerequisites
- Python
- Node.js and npm
- Git
- AI model API

### Backend Setup
1. Navigate to backend directory
2. Create and activate a Python virtual environment
3. Install the required dependencies:
   
   `pip install -r requirements.txt`

4. Rename .env.example to .env and provide the required configuration for AI model API
5. Create the vector database by running the script Backend/embedding.py

### Frontend Setup
1. Navigate to Frontend directory
2. Install dependencies:
    `npm install`

### Running the Application
#### Configuration
Depending on your environment, you may need to adjust the following:
- In Backend/main.py, variable `allow_origins` allows addresses
- In Frontend/src/App.vue, function `fetch` must match stream API address

#### Run
- Start the backend from the Backend directory:

    `uvicorn main:app --reload --port 8000`

- Start the frontend from the Frontend directory in a seprate terminal by running:

    `npm run dev`

- Open the local URL displayed in the terminal (usually http://localhost:5173).

Example questions are provided at [Questions](Questions.txt)

## Known Issues and Future Improvements

- Vue file has css and html, is it optimal?
- No Background Image, Unstable
- Description UI
- Model practical uptime
- UI Responsivity
- Loading UI for answer
- Role Confusion in some continues chats (Example not recorded)

## License

This project is licensed under the MIT License - see the [License](LICENSE.md) file for details.
