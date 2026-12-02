The Smart Campus Query Bot is an AI-powered web application designed to simplify access to essential campus-related information for students and faculty. In many educational institutions, students frequently ask repetitive questions about timetables, faculty contact details, exam schedules, attendance, and academic resources. This project aims to address that inefficiency by providing a centralized, intelligent system that delivers instant and accurate responses.

The system is built using Python and a lightweight web framework such as Streamlit, making it easy to deploy and use. It combines structured datasets (like timetables and faculty information stored in JSON or a database) with natural language processing techniques to understand user queries. The bot can interpret questions in a conversational manner and map them to relevant data, ensuring a smooth user experience.

One of the key features of the project is its ability to handle multiple types of queries. For example, users can request a specific class timetable, check a faculty member’s schedule, or retrieve contact information. Additionally, the system can be extended with a resource recommender module that suggests study materials based on subjects or topics.

To enhance intelligence and flexibility, optional integration with advanced AI APIs can be implemented, allowing the bot to handle more complex queries beyond keyword matching. This makes the system scalable and adaptable for future improvements.

Overall, the Smart Campus Query Bot reduces manual effort, saves time, and improves communication within the campus. It serves as a practical solution for modern educational environments by leveraging AI to automate routine information access, thereby enhancing productivity and user satisfaction.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Questions about exams, fees, attendance and the timetable are answered instantly from
the built-in campus data (`CAMPUS_DATA` in `app.py`). To enable AI answers for
everything else, provide an OpenAI key either as an environment variable
(`OPENAI_API_KEY=...`) or in `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "sk-..."
```

Without a key the app still runs and answers from campus data only.
