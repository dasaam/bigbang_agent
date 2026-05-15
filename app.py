import json
import uuid
from typing import Any

import streamlit as st

from agents.multi_agent_graph import stream_docops_ui


APP_TITLE = "Bigbang RAG"
HITL_PENDING_MESSAGE = "Aguarde un momento, se está consultando con un humano."


def _init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"streamlit-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_human_review" not in st.session_state:
        st.session_state.pending_human_review = None


def _format_value(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return str(value)


def _render_payload(payload: dict[str, Any]) -> None:
    visible_items = [
        (key, value)
        for key, value in payload.items()
        if key not in {"messages", "force_review"}
    ]

    if not visible_items:
        st.caption("Sin salida visible para esta etapa.")
        return

    for key, value in visible_items:
        st.markdown(f"**{key}**")
        text = _format_value(value)
        if len(text) > 250 or "\n" in text:
            st.code(text, language="text")
        else:
            st.write(text)


def render_trace(events: list[dict[str, Any]], final_result: dict[str, Any] | None) -> None:
    if not events and not final_result:
        return

    st.markdown("**Pensamiento / traza del agente**")

    for event in events:
        label = event.get("label", event.get("node", "STEP"))
        description = event.get("description", "")
        step = event.get("step", "?")
        title = f"Paso {step}: {label}"
        with st.expander(title, expanded=False):
            if description:
                st.caption(description)
            _render_payload(event.get("payload", {}))

    if final_result:
        with st.expander("Resultado final", expanded=False):
            st.write(f"Thread: `{final_result.get('thread_id', st.session_state.thread_id)}`")
            st.write(f"Quality score: `{final_result.get('quality_score', 0.0)}`")
            st.write(f"Iteraciones: `{final_result.get('iterations', 0)}`")
            if final_result.get("interrupted"):
                st.warning(HITL_PENDING_MESSAGE)
                payload = final_result.get("interrupt_payload")
                if payload:
                    st.markdown("**Payload HITL pendiente**")
                    st.code(_format_value(payload), language="json")


def render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_trace(
                    message.get("trace", []),
                    message.get("final_result"),
                )


def run_agent_turn(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    events: list[dict[str, Any]] = []
    final_result: dict[str, Any] | None = None

    with st.chat_message("assistant"):
        status = st.status("Ejecutando Bigbang RAG...", expanded=True)

        try:
            for update in stream_docops_ui(
                prompt,
                thread_id=st.session_state.thread_id,
                force_review=False,
            ):
                if update.get("type") == "event":
                    events.append(update)
                    status.write(
                        f"Paso {update.get('step')}: {update.get('label', update.get('node'))}"
                    )
                elif update.get("type") == "final":
                    final_result = update
        except Exception as exc:
            status.update(label="Error ejecutando Bigbang RAG", state="error")
            answer = f"Ocurrió un error al ejecutar el agente: {exc}"
            st.error(answer)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "trace": events,
                    "final_result": final_result,
                }
            )
            return

        final_result = final_result or {}
        if final_result.get("interrupted"):
            answer = HITL_PENDING_MESSAGE
            st.session_state.pending_human_review = {
                "thread_id": final_result.get("thread_id", st.session_state.thread_id),
                "interrupt_payload": final_result.get("interrupt_payload"),
            }
            status.update(label="Pendiente de revisión humana", state="complete")
        else:
            answer = final_result.get("answer") or "No se obtuvo respuesta del agente."
            status.update(label="Respuesta generada", state="complete")

        st.markdown(answer)
        render_trace(events, final_result)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "trace": events,
            "final_result": final_result,
        }
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _init_session_state()

    st.title(APP_TITLE)
    st.caption("Asistente RAG multiagente para consultar los documentos indexados.")

    with st.sidebar:
        st.subheader("Sesión")
        st.write(f"Thread: `{st.session_state.thread_id}`")
        if st.button("Nueva conversación", use_container_width=True):
            st.session_state.thread_id = f"streamlit-{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.session_state.pending_human_review = None
            st.rerun()

        if st.session_state.pending_human_review:
            st.warning(HITL_PENDING_MESSAGE)

    render_chat_history()

    prompt = st.chat_input("Escribe tu pregunta sobre los documentos...")
    if prompt:
        run_agent_turn(prompt)


if __name__ == "__main__":
    main()
