import os
import hashlib

import streamlit as st

from engines.persona_prompt import build_persona_prompt
from engines.llm_router import stream_reply
from engines.voice_bridge import VOICE_PRESETS, transcribe_audio_fast, synthesize_speech_fast
from engines.drive_storage import read_markdown_file, upsert_markdown_file, cleanup_rotating_storage
from engines.doc_generator import generate_pdf_bytes

st.set_page_config(page_title='Thawfiq Assistant', page_icon='⚡', layout='centered')

# Load secrets into environment variables (safe if no secrets.toml exists)
for k in ['APP_PASSWORD', 'GROQ_API_KEY', 'GEMINI_API_KEY']:
    try:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = st.secrets[k]
    except Exception:
        pass

if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title('⚡ Thawfiq Assistant')
    app_password = os.getenv('APP_PASSWORD')
    if not app_password:
        st.error('APP_PASSWORD is not configured. Set it in .streamlit/secrets.toml or as an environment variable.')
        st.stop()
    pwd = st.text_input('Password', type='password')
    if st.button('Unlock', use_container_width=True):
        if pwd == app_password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error('Invalid password')
    st.stop()

if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'drive_context' not in st.session_state:
    try:
        st.session_state.drive_context = read_markdown_file('profile.md') or ''
    except Exception:
        st.session_state.drive_context = ''
    try:
        cleanup_rotating_storage(30)
    except Exception:
        pass

# Mode Switcher: Companion vs Language Mode (Learning Mode & Speaking Mode)
st.markdown('### ⚡ Thawfiq Assistant')
app_mode_label = st.radio('Mode', ['Companion', 'Language Mode'], horizontal=True, label_visibility='collapsed')
app_mode = 'language' if app_mode_label == 'Language Mode' else 'companion'

sub_mode = 'speaking'
target_language = 'English'
if app_mode == 'language':
    c_sub, c_lang = st.columns(2)
    with c_sub:
        sub_label = st.selectbox('Language Sub-Mode', ['Speaking Mode (Live)', 'Learning Mode (5-Step)'])
        sub_mode = 'learning' if 'Learning' in sub_label else 'speaking'
    with c_lang:
        target_language = st.selectbox('Target Language', ['English', 'Tamil', 'Tanglish', 'Hindi', 'French', 'Spanish'])

with st.expander('⚙️ Voice, Drive & Doc Studio', expanded=False):
    selected_voice_label = st.selectbox('Voice (Swappable Anytime)', list(VOICE_PRESETS.keys()), index=0)
    selected_voice_id = VOICE_PRESETS[selected_voice_label]
    auto_tts = st.toggle('Auto Voice Reply (<2s Fast TTS)', value=True)
    if st.button('Save Chat Summary to Drive Permanent Storage'):
        summary = '\n'.join(f"{m['role']}: {m['content']}" for m in st.session_state.messages[-10:])
        try:
            upsert_markdown_file('language_progress.md', summary)
            st.success('Saved to Drive!')
        except Exception as e:
            st.error(f'Could not save to Drive: {e}')
    if st.session_state.messages:
        last_txt = st.session_state.messages[-1]['content']
        st.download_button(
            'Download Last Reply as PDF',
            data=generate_pdf_bytes('Thawfiq Assistant Note', last_txt),
            file_name='thawfiq_note.pdf',
            mime='application/pdf',
        )

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])

audio_val = st.audio_input('🎙️ Speak (Tamil / English / Tanglish)')
user_text = st.chat_input('Type or translate anything...')

prompt_input = None
if user_text:
    # Typed text always wins (the audio widget keeps its value across reruns)
    prompt_input = user_text
elif audio_val is not None:
    audio_bytes = audio_val.read()
    audio_hash = hashlib.md5(audio_bytes).hexdigest() if audio_bytes else None
    if audio_hash and st.session_state.get('last_audio_hash') != audio_hash:
        st.session_state.last_audio_hash = audio_hash
        with st.spinner('⚡ Listening...'):
            prompt_input = transcribe_audio_fast(audio_bytes)

if prompt_input:
    st.session_state.messages.append({'role': 'user', 'content': prompt_input})
    with st.chat_message('user'):
        st.markdown(prompt_input)

    sys_prompt = build_persona_prompt(
        app_mode=app_mode,
        sub_mode=sub_mode,
        target_language=target_language,
        memory_context=st.session_state.drive_context,
    )

    with st.chat_message('assistant'):
        full_reply = st.write_stream(stream_reply(st.session_state.messages, sys_prompt))
        if auto_tts and full_reply:
            audio_out = synthesize_speech_fast(full_reply, voice_id=selected_voice_id)
            if audio_out:
                st.audio(audio_out, format='audio/mp3', autoplay=True)

    st.session_state.messages.append({'role': 'assistant', 'content': full_reply})

