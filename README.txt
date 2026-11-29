ESTATEAI SYNTHETIC DATASET
==========================

This package contains synthetic demonstration data for the EstateAI development project.

CONTENTS
- properties.csv: 5,000 synthetic property records
- communities.csv: 100 community records
- agents.csv: 100 fictional agent profiles
- developers.csv: 30 fictional developer profiles
- faqs.csv: 50 chatbot FAQ pairs
- company_knowledge.json: platform information and safe-answering rules
- estateai_demo.sqlite: SQLite database containing all six datasets/tables

IMPORTANT
All properties, prices, descriptions, agents, phone numbers, email addresses and developers are fictional.
Community labels may refer to real Dubai areas, but the generated property records are not real listings.
Do not advertise these records, contact the placeholder agents, or use the prices as market estimates.
Use this package for coding, demos, testing and portfolio presentation only.

CSV RELATIONSHIPS
properties.community_id -> communities.community_id
properties.agent_id -> agents.agent_id
properties.developer_id -> developers.developer_id

QUICK START
1. Extract the ZIP file.
2. Open the extracted folder in VS Code.
3. Start by opening properties.csv and faqs.csv.
4. Your Python chatbot can load CSV data with Python's built-in csv module or pandas.
5. Use the SQLite file when you are ready to query listings with SQL.

All records include synthetic_record/synthetic_demo_content flags where applicable.
