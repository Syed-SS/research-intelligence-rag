import json

def extract_response(result):
    """Validate and extract answer and source references."""

    if not isinstance(result, dict):
        raise ValueError("Unexpected response format from LightRAG.")

    if result.get("status") == "failure":
        raise RuntimeError(
            result.get("message") or "LightRAG could not answer this query."
        )

    llm_response = result.get("llm_response")

    if not isinstance(llm_response, dict):
        raise ValueError("The response does not contain valid LLM data.")

    if llm_response.get("is_streaming"):
        raise ValueError("Streaming responses are not supported in this interface.")

    answer = llm_response.get("content")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("LightRAG returned an empty answer.")

    data = result.get("data", {})

    if not isinstance(data, dict):
        data = {}

    references = data.get("references", [])

    if not isinstance(references, list):
        references = []

    return answer.strip(), references

def safe_json_for_script(value):
    """Serialize a value safely for embedding inside an HTML script element."""

    return (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

def prepare_reference_display(references):
    """Return safe, deduplicated source labels for UI display."""

    if not isinstance(references, list):
        return []

    prepared = []
    seen = set()

    for reference in references:
        if not isinstance(reference, dict):
            continue

        raw_path = reference.get("file_path")
        raw_id = reference.get("reference_id")

        file_path = raw_path.strip() if isinstance(raw_path, str) else ""
        reference_id = str(raw_id).strip() if raw_id is not None else ""

        # Handle both Windows and POSIX path separators.
        filename = file_path.replace("\\", "/").rstrip("/").split("/")[-1]

        if not filename:
            filename = f"Source {reference_id}" if reference_id else "Unnamed source"

        if not reference_id:
            reference_id = str(len(prepared) + 1)

        # Deduplicate by full normalized path when available.
        # Otherwise use the reference ID.
        identity = (
            file_path.replace("\\", "/").casefold()
            if file_path
            else f"id:{reference_id}".casefold()
        )

        if identity in seen:
            continue

        seen.add(identity)
        prepared.append((filename, reference_id))

    return prepared


def clear_visitor_session(session_state):
    """Clear visitor API key state and Live RAG chat history."""

    session_state["visitor_key_enabled"] = False
    session_state["visitor_api_key_input"] = ""
    session_state["live_messages"] = []