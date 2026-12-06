import os
import tempfile

import streamlit as st

from mymodule.myllm import summary_agent
from mymodule.sound2text import transcribe_audio_with_diarization


st.set_page_config(
    page_title="AI 통화내역 분석기",
    page_icon="",
    layout="wide",
)


def reset_analysis():
    st.session_state.uploaded_file = None
    st.session_state.transcript = ""
    st.session_state.analysis_result = ""
    st.session_state.error_message = ""
    st.session_state.status_message = ""
    st.session_state.is_processing = False
    st.session_state.audio_uploader = None


for key, default in {
    "uploaded_file": None,
    "transcript": "",
    "analysis_result": "",
    "error_message": "",
    "status_message": "",
    "is_processing": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


st.title("AI 통화내역 분석기")
st.write("음성 파일을 업로드하여 통화 내용을 자동으로 분석합니다.")

uploaded_file = st.file_uploader(
    "음성 파일 업로드",
    type=["wav", "mp3"],
    accept_multiple_files=False,
    key="audio_uploader",
)

if uploaded_file is not None:
    st.session_state.uploaded_file = uploaded_file
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    if file_extension not in {".wav", ".mp3"}:
        st.error("지원하지 않는 파일 형식입니다. MP3 또는 WAV 파일만 업로드할 수 있습니다.")
    else:
        st.caption(f"업로드 파일: {uploaded_file.name}")

col1, col2 = st.columns([1, 1])

with col1:
    analyze_clicked = st.button(
        "분석하기",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.is_processing,
    )

with col2:
    reset_clicked = st.button(
        "초기화",
        use_container_width=True,
        disabled=st.session_state.is_processing,
    )

if reset_clicked:
    reset_analysis()
    st.rerun()

if analyze_clicked:
    st.session_state.error_message = ""
    st.session_state.status_message = ""
    st.session_state.transcript = ""
    st.session_state.analysis_result = ""

    if uploaded_file is None:
        st.session_state.error_message = "분석할 음성 파일을 먼저 업로드해 주세요."
    else:
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        if file_extension not in {".wav", ".mp3"}:
            st.session_state.error_message = (
                "지원하지 않는 파일 형식입니다. MP3 또는 WAV 파일만 업로드할 수 있습니다."
            )
        else:
            st.session_state.is_processing = True

            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=file_extension,
                    delete=False,
                ) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                with st.status("STT 변환 중...", expanded=True) as status:
                    st.write("업로드된 음성 파일을 텍스트로 변환하고 있습니다.")
                    transcript = transcribe_audio_with_diarization(temp_path)

                    if not transcript or not transcript.strip():
                        raise RuntimeError(
                            "음성 인식 결과가 없습니다. 다른 음성 파일로 다시 시도해 주세요."
                        )

                    st.session_state.transcript = transcript
                    status.update(label="STT 변환 완료", state="complete")

                with st.status("AI Agent 분석 중...", expanded=True) as status:
                    st.write("변환된 통화 내용을 주요 항목으로 분석하고 있습니다.")
                    analysis_result = summary_agent(transcript)

                    if not analysis_result or not str(analysis_result).strip():
                        raise RuntimeError("AI 분석 결과를 생성하지 못했습니다.")

                    st.session_state.analysis_result = str(analysis_result)
                    status.update(label="AI Agent 분석 완료", state="complete")

                st.session_state.status_message = "분석이 완료되었습니다."
            except Exception as exc:
                st.session_state.error_message = f"분석 중 오류가 발생했습니다: {exc}"
                st.session_state.status_message = ""
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)
                st.session_state.is_processing = False

if st.session_state.status_message:
    st.success(st.session_state.status_message)

if st.session_state.error_message:
    st.error(st.session_state.error_message)

st.divider()
st.subheader("분석 결과")

st.markdown("### 1. STT 변환 결과")
if st.session_state.transcript:
    st.text_area(
        "변환된 통화 텍스트",
        value=st.session_state.transcript,
        height=240,
        disabled=True,
        label_visibility="collapsed",
    )
else:
    st.info("아직 STT 변환 결과가 없습니다.")

st.markdown("### 2. AI Agent 분석 결과")
if st.session_state.analysis_result:
    st.markdown(st.session_state.analysis_result)
else:
    st.info("아직 AI 분석 결과가 없습니다.")
