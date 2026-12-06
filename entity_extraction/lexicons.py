"""Small, openly editable word lists used by the rule-based fallback extractor.

These are *lookup tables*, not extraction results: the extractor only reports a
term when it actually appears in the uploaded document.
"""

TECHNOLOGIES = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Rust", "Scala", "Kotlin", "SQL",
    "MySQL", "PostgreSQL", "SQLite", "MongoDB", "Redis", "Cassandra", "Neo4j", "Elasticsearch",
    "Apache Kafka", "Kafka", "Apache Spark", "Spark", "Hadoop", "Airflow", "Docker", "Kubernetes",
    "Terraform", "Jenkins", "AWS", "Azure", "GCP", "Google Cloud", "Snowflake", "Databricks",
    "TensorFlow", "PyTorch", "Keras", "scikit-learn", "Pandas", "NumPy", "NetworkX", "PyVis",
    "Streamlit", "FastAPI", "Flask", "Django", "React", "Angular", "Vue.js", "Node.js", "GraphQL",
    "Tableau", "Power BI", "Git", "GitHub", "Linux", "BERT", "GPT-4", "spaCy", "OpenCV",
    "Hugging Face", "LangChain", "Groq", "pytest", "Matplotlib", "Jupyter",
]

PRODUCTS = [
    "ChatGPT", "Gmail", "Android", "iPhone", "Alexa", "Copilot", "Gemini", "Claude",
    "Photoshop", "Excel", "Kindle", "Windows",
]

ORGANIZATIONS = [
    "Google", "Microsoft", "Amazon", "Meta", "Apple", "OpenAI", "Anthropic", "IBM", "Oracle",
    "Intel", "NVIDIA", "Tesla", "Infosys", "Wipro", "TCS", "Accenture", "Netflix", "Uber",
    "Spotify", "Stanford", "MIT", "Salesforce", "Adobe", "SAP", "Cisco", "Samsung",
]

LOCATIONS = [
    "Mumbai", "Pune", "Delhi", "New Delhi", "Bengaluru", "Bangalore", "Hyderabad", "Chennai",
    "Kolkata", "Ahmedabad", "Nashik", "Nagpur", "Maharashtra", "India", "New York", "London",
    "Paris", "Berlin", "Tokyo", "Singapore", "Dubai", "Sydney", "Toronto", "San Francisco",
    "Seattle", "Boston", "Austin", "Mountain View", "Palo Alto", "Cambridge", "Amsterdam",
    "Zurich", "Beijing", "Shanghai", "California", "Texas", "United States", "United Kingdom",
    "USA", "UK", "Canada", "Germany", "France", "Japan", "China", "Australia", "Brazil",
    "Europe", "Asia",
]

CONCEPTS = [
    "machine learning", "deep learning", "natural language processing", "computer vision",
    "data science", "data analysis", "data engineering", "knowledge graph", "neural network",
    "artificial intelligence", "big data", "cloud computing", "cybersecurity", "data mining",
    "reinforcement learning", "generative AI", "information retrieval", "data visualization",
    "software engineering", "statistics", "database management", "entity extraction",
    "prompt engineering", "supply chain management",
]

ORG_SUFFIXES = {
    "Inc", "Ltd", "Limited", "LLC", "Corp", "Corporation", "Co", "Company", "Technologies",
    "Systems", "Labs", "Lab", "Solutions", "University", "Institute", "Institutes", "College",
    "School", "Foundation", "Group", "Bank", "Association", "Agency", "Ministry", "Department",
    "Council", "Hospital", "Studios", "Networks", "Software", "Consulting", "Partners",
    "Ventures", "Research", "Services", "Academy", "Pvt",
}

ORG_PREFIXES = {"University", "Institute", "College", "Bank", "Ministry", "Department", "Academy", "School", "Council"}

TITLES = {"Dr", "Prof", "Professor", "Mr", "Mrs", "Ms"}

ROLE_WORDS = (
    "CEO|CTO|CFO|COO|founder|co-founder|cofounder|director|manager|engineer|scientist|analyst|"
    "lecturer|professor|head|lead|intern|developer|researcher|architect|president|chairman|"
    "student|teacher|author|consultant|designer|programmer|chief [A-Za-z]+ officer"
)

PERSON_VERBS = (
    "works|worked|working|joined|leads|led|founded|co-founded|said|says|studied|studies|manages|"
    "managed|presented|serves|served|heads|headed|teaches|taught|lives|lived|graduated|holds|"
    "earned|received|completed|published|wrote|moved|specializes|specialises|knows|mentors|"
    "mentored|supervised|supervises|joins"
)

# Words that start a sentence but are not names.
STOP_START = {
    "The", "A", "An", "In", "On", "At", "By", "For", "From", "With", "And", "But", "Or", "If", "As",
    "After", "Before", "During", "Since", "While", "When", "Where", "This", "That", "These", "Those",
    "He", "She", "They", "It", "We", "Our", "Their", "His", "Her", "Its", "I", "You", "Your",
    "However", "Also", "Additionally", "Moreover", "Furthermore", "Meanwhile", "Today", "Currently",
    "Recently", "Overall", "Together", "Both", "Each", "Many", "Several", "Some", "All", "Most",
    "Over", "Under", "Between", "Through", "Using", "Based", "Located", "Founded", "Developed",
    "Built", "Please", "Note", "Figure", "Table", "Section", "Chapter", "Page", "Abstract",
    "Introduction", "Conclusion", "References", "Summary", "Overview", "Contact", "Key",
    "Later", "Earlier", "Soon", "Then", "Now", "Next", "Finally", "First", "Second", "Third", "Last",
    "Initially", "Eventually", "Afterwards", "Subsequently", "Often", "Usually", "Sometimes", "Still",
    "Yet", "Thus", "Therefore", "Hence", "Instead", "Otherwise", "Because", "Although", "Though",
    "Unlike", "Like", "Despite", "Within", "Without", "Across", "Among", "About", "Against", "Once",
    "Until", "Whereas", "So", "Not", "Only", "Even", "Just", "Here", "There", "Yesterday", "Tomorrow",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
}
