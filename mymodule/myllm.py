# 코드작성
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage
import dotenv

dotenv.load_dotenv()

def summary_agent(text):
    model = init_chat_model(
        "gemini-3.5-flash-lite",
        model_provider="google-genai",
        temperature=0.3,
    )

    system_msg = SystemMessage("당신은 통화 내용을 정확하고 간결하게 정리하는 도우미입니다.")
    human_msg = HumanMessage(f"""아래 통화 내용을 다음 형식으로 분석해주세요.

## 통화 내용 요약
통화의 목적과 핵심 결론을 간결하게 정리합니다.

## 주요 논의 사항
통화 중 중요하게 논의된 내용을 항목별로 정리합니다.

## 주요 요청 및 이슈
요청사항과 해결이 필요한 문제를 정리합니다. 없으면 '없음'이라고 씁니다.

## 후속 조치
담당자와 수행할 일이 확인되는 경우에만 정리합니다. 정해지지 않은 내용은 추측하지 않습니다.

## 통화 내용
인식된 내용을 읽기 쉽게 정리해 덧붙입니다. 화자 1과 화자 2는 문맥이 명확한 경우에만 '상담사', '고객'으로 바꾸고, 화자가 바뀌면 줄을 바꿉니다.

음성 인식 결과가 불완전할 수 있으므로 들리지 않거나 확인할 수 없는 내용을 만들어내지 말고, 불확실한 부분은 불확실하다고 표시하세요.

### 음성 인식 결과
{text}
""")

    # Use with chat models
    messages = [system_msg, human_msg]
    response = model.invoke(messages)  # Returns AIMessage

    # print(response.text)
    return response.text