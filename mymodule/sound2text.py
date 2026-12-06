import speech_recognition as sr
import librosa
import numpy as np
from sklearn.cluster import KMeans
import soundfile as sf
import tempfile
import os
import dotenv

def extract_features(y, sample_rate):
    pitches, magnitudes = librosa.piptrack(y=y, sr=sample_rate)
    pitch = np.mean(pitches[pitches > 0])
    volume = np.mean(magnitudes)
    return [pitch, volume]

def transcribe_audio_with_diarization(audio_file):
    # 오디오 파일 로드
    y, sample_rate = librosa.load(audio_file)

    # 음성 인식기 초기화
    recognizer = sr.Recognizer()

    # 오디오를 5초 단위로 분할
    segment_length = 5 * sample_rate
    segments = [y[i:i+segment_length] for i in range(0, len(y), segment_length)]

    # 각 세그먼트의 특성 추출
    features = [extract_features(segment, sample_rate) for segment in segments]

    # KMeans 클러스터링 수행 (2명의 화자 가정)
    kmeans = KMeans(n_clusters=2, random_state=0).fit(features)

    # 각 세그먼트에 대해 화자 식별 및 음성 인식 수행

    result = """\n\n"""

    for i, segment in enumerate(segments):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
            sf.write(temp_wav.name, segment, sample_rate)

        try:
            with sr.AudioFile(temp_wav.name) as source:
                audio = recognizer.record(source)
            text = recognizer.recognize_google(audio, language="ko-KR")
            speaker = f"화자 {kmeans.labels_[i] + 1}"

            result += f"""{speaker}: {text}\n\n"""

            print(f"{speaker}: {text}")
        except sr.UnknownValueError:
            print("음성을 인식할 수 없습니다.")
        except sr.RequestError as e:
            print(f"음성 인식 서비스에 오류가 발생했습니다; {e}")
        finally:
            os.unlink(temp_wav.name)

    return result