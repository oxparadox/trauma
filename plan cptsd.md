Для задачи данные нескольких типов: **реальные терапевтические диалоги**, **PTSD/trauma-specific данные** и **синтетические диалоги для отладки самой архитектуры**.

### 1. Реальные консультации

[Amod/mental_health_counseling_conversations на Hugging Face](https://huggingface.co/datasets/Amod/mental_health_counseling_conversations?utm_source=chatgpt.com)

**3 512 реальных пар** «человек → ответ психолога», собранных с двух публичных mental-health платформ. Английский. Данные анонимизированы. Лицензия RAIL-D: для некоммерческого исследования свободное использование, коммерческое требует соблюдения условий лицензии. [Hugging Face](https://huggingface.co/datasets/nahreennazrana/mental_health_counseling_conversations?utm_source=chatgpt.com)

это практически готовый формат:

```text
user_message → therapist_response
```

И можно делать из него задачи:

- классификация интента;
- определение типа запроса;
- reranking нескольких ответов;
- оценка качества ответа;
- обучение модели выбирать стратегию ответа;
- retrieval;
- fine-tuning небольшой модели.

---

### 2. PTSD/травма: TIDE

[TIDE — Trauma-Informed Dialogue for Empathy](https://huggingface.co/datasets/yenopoya/TIDE?utm_source=chatgpt.com)

Это уже непосредственно **PTSD / trauma-informed dialogue**. 500 виртуальных PTSD-персон, по 20 диалогов на каждую, то есть около **10 000 двухходовых диалогов**. Сценарии были клинически просмотрены специалистом по PTSD. [Hugging Face](https://huggingface.co/datasets/yenopoya/TIDE?utm_source=chatgpt.com)

Но важный нюанс: **это синтетика**. Поэтому TIDE прежде всего для разработки и проверки пайплайна.

---

### 3. Thousand Voices of Trauma

[Thousand Voices of Trauma на Hugging Face](https://huggingface.co/datasets/yenopoya/thousand-voices-trauma?utm_source=chatgpt.com)

Это **3 000 синтетических терапевтических диалогов**, построенных вокруг Prolonged Exposure therapy для PTSD: 500 клиентов × 6 этапов терапии. Есть разные виды травмы, симптомы вроде кошмаров, диссоциации, употребления веществ и т. п. [Hugging Face](https://huggingface.co/datasets/yenopoya/thousand-voices-trauma?utm_source=chatgpt.com)

Особенно полезна структура: можно исследовать не только «какой ответ дать», но и **как меняется состояние человека по ходу разговора**.

---

### 4. Реальные клинические интервью

[DAIC-WOZ Database](https://dcapswoz.ict.usc.edu/?utm_source=chatgpt.com)

Там **189 реальных клинических интервью**, включая транскрипты, аудио, видео и анкеты; корпус предназначен для исследования distress, depression, anxiety и PTSD. Доступ выдаётся исследователям/некоммерческим организациям после заявки. [DAIC-WOZ](https://dcapswoz.ict.usc.edu/?utm_source=chatgpt.com)

**не только текст**, но и связь между речью, состоянием и контекстом.

---

### 5. IndieMH

[IndieMH на Hugging Face](https://huggingface.co/datasets/as3eem/IndieMH?utm_source=chatgpt.com)

Реальные терапевтические сессии, плюс разметка эмоций и dialogue acts; есть английский и Hindi-English code-mixing. Доступ ограничен некоммерческим академическим исследованием. [Hugging Face](https://huggingface.co/datasets/as3eem/IndieMH/blob/main/README.md?utm_source=chatgpt.com)

---

### Собрать такой эксперимент


Отдельный **research playground**:

```text
                    ┌── mental-health counselling
                    │
                    ├── trauma / PTSD
разные датасеты ────┤
                    ├── general dialogue
                    │
                    └── synthetic trauma dialogue
                              │
                              ▼
                    ┌─────────────────┐
                    │ preprocessing   │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ intent / state  │
                    │ classification  │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ candidate       │
                    │ responses       │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ reranker / LLM  │
                    └─────────────────┘
```

Специально **не привязывать проект к PTSD**. PTSD-данные можно использовать как один из доменов, а саму архитектуру исследовать шире: **как разговорный ассистент выбирает следующую стратегию ответа по контексту диалога**.

Это очень близко к тому, что уже есть, только теперь появляется публичный экспериментальный корпус.

Далее - исследовательская задача: **можно ли заменить дорогой LLM-reranker маленькой моделью, обученной на человеческих/клинических ответах, и что при этом теряется**. 