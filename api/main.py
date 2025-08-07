from flask import Flask, request, jsonify
from pinecone_util import index_document_to_pinecone, delete_doc_from_pinecone, show_metadata
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
from pydantic_models import QueryInput
from langchain_util import get_rag_chain, get_simple_chain
import os
import ast
import re
import logging
# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Set up logging
logging.basicConfig(level=logging.ERROR,
                    format='%(asctime)s - %(levelname)s - %(message)s')


@app.route("/")
def home():
    return "Hello from ANBGPT! V.1.0"

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    try:
        query_input = QueryInput(**data)
    except Exception as e:
        logging.error(f"Error in input data: {str(e)}")
        return jsonify({"error": "Invalid input data"}), 400

    chat_sessionID = query_input.chat_sessionID
    if not chat_sessionID:
        return jsonify({"error": "No session assigned"}), 400

    chat_history = []
    if query_input.history:
        chat_history = [entry.model_dump() for entry in query_input.history]

    simple_chain = get_simple_chain(query_input.sources)
    general_response = simple_chain.invoke({
        "input": query_input.question,
        "chat_history": chat_history
    })

    response_text = general_response['text'].strip()
    print("RESPONSE MAIN::", response_text)

    # === CASE 1: Google Search ===
    if response_text == "Google_Search":
        return jsonify({
            "answer": "This question needs online search. Triggering Google...",
            "highlighted_contexts": []
        })

    # === CASE 2: General Response (not a list, not Google) ===
    if not (response_text.startswith("[") and response_text.endswith("]")):
        return jsonify({
            "answer": response_text,
            "highlighted_contexts": []
        })

    # === CASE 3: Extract sources and continue to RAG ===
    extractedSources = []
    try:
        import ast, re
        fixed_response_text = re.sub(r'\b([a-zA-Z0-9_\-\.]+\.pdf)\b', r'"\1"', response_text)
        file_list = ast.literal_eval(fixed_response_text)
        if isinstance(file_list, list) and all(isinstance(f, str) for f in file_list):
            extractedSources = file_list
            print("SOURCES::", extractedSources)
        else:
            logging.warning("Parsed list is not a list of strings.")
            return jsonify({
                "answer": "The system could not understand the source list.",
                "highlighted_contexts": []
            })
    except Exception as e:
        logging.error(f"Error parsing file list: {str(e)}")
        return jsonify({
            "answer": "Failed to parse the document sources.",
            "highlighted_contexts": []
        })

    # === RAG Chain ===
    rag_chain = get_rag_chain(extractedSources, chat_sessionID)
    rag_response = rag_chain.invoke({
        "input": query_input.question,
        "chat_history": chat_history
    })

    # === Extract contexts ===
    highlighted_contexts = []
    answer_text = rag_response.get("answer")

    for context in rag_response.get("context", []):
        if hasattr(context, 'page_content'):
            context_text = context.page_content
            metadata = context.metadata if hasattr(context, 'metadata') else {}
            highlighted_contexts.append({
                "page": metadata.get("page", None),
                "source": metadata.get("source", None),
                "language": metadata.get("language", None),
                "context_text": context_text,
                "sessionID":metadata.get("sessionID")
            })

    return jsonify({
        "answer": answer_text,
        "highlighted_contexts": highlighted_contexts,
    })


# we sending 2 things one is file list or file and chatsesssionId.. 
@app.route("/upload-doc", methods=["POST"])
def index_document():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    files = request.files.getlist('file')
    allowed_extensions = ['.pdf']
    chat_sessionID=request.form.get("chat_sessionID")
    results = []

    for file in files:
        filename = file.filename
        file_extension = os.path.splitext(filename)[1].lower() # type: ignore

        if file_extension not in allowed_extensions:
            results.append({
                "filename": filename,
                "status": "error",
                "message": f"Unsupported file type: {file_extension}"
            })
            continue

        try:

            temp_file_path = filename  # no path change

            file.save(temp_file_path) # type: ignore
            success = index_document_to_pinecone(temp_file_path, chat_sessionID)  # type: ignore

            os.remove(temp_file_path) # type: ignore

            if success:
                results.append({
                    "filename": filename,
                    "status": "success",
                    "message": "Indexed successfully"
                })
            else:
                results.append({
                    "filename": filename,
                    "status": "error",
                    "message": "Failed to index"
                })

        except Exception as e:
            results.append({
                "filename": filename,
                "status": "error",
                "message": str(e)
            })

    return jsonify({
        "summary": {
            "total_files": len(files),
            "success": sum(1 for r in results if r["status"] == "success"),
            "errors": sum(1 for r in results if r["status"] == "error"),
            "duplicates": sum(1 for r in results if r["status"] == "exists")
        },
        "results": results
    })

@app.route('/delete-doc', methods=['DELETE'])
def delete_document():
    try:

        chat_sessionID=request.form.get('chat_sessionID')

        if not chat_sessionID:
            return jsonify({"error": "source is required"}), 400

        message = delete_doc_from_pinecone(chat_sessionID)

        if "Successfully deleted" in message:  # type: ignore
            return jsonify({"message": message}), 200
        else:
            return jsonify({"error": message}), 500
    except Exception as e:
        logging.error(f"Error deleting document: {str(e)}", exc_info=True)
        return jsonify({"error": "An error occurred while deleting the document"}), 500


@app.route("/show-docs", methods=["GET"])
def show_metaData():
    chat_sessionID=request.form.get('chat_sessionID')
    documents = show_metadata(chat_sessionID) # type: ignore
    return jsonify(documents)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)