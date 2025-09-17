import warnings
warnings.filterwarnings('ignore')
from crewai import LLM
import os
import yaml
from crewai import Agent, Task, Crew
from typing import List
from pydantic import BaseModel, Field

# NVIDIA_API_KEY=<your-api-key>
llm = LLM(
    model="nvidia_nim/meta/llama3-70b-instruct",
    temperature=0.7
)


files = {
    'agents': r'path\to\agents.yaml',
    'tasks': r'path\to\tasks.yaml'
}

configs = {}
for config_type, file_path in files.items():
    with open(file_path, 'r') as file:
        configs[config_type] = yaml.safe_load(file)

# Assign loaded configurations to specific variables
agents_config = configs['agents']
tasks_config = configs['tasks']



class TaskEstimate(BaseModel):
    task_name: str = Field(..., description="Name of the task")
    estimated_time_hours: float = Field(..., description="Estimated time to complete the task in hours")
    required_resources: List[str] = Field(..., description="List of resources required to complete the task")

class Milestone(BaseModel):
    milestone_name: str = Field(..., description="Name of the milestone")
    tasks: List[str] = Field(..., description="List of task IDs associated with this milestone")

class ProjectPlan(BaseModel):
    tasks: List[TaskEstimate] = Field(..., description="List of tasks with their estimates")
    milestones: List[Milestone] = Field(..., description="List of project milestones")

# Creating Agents
project_planning_agent = Agent(
  config=agents_config['project_planning_agent'],llm=llm
)

estimation_agent = Agent(
  config=agents_config['estimation_agent'],llm=llm
)

resource_allocation_agent = Agent(
  config=agents_config['resource_allocation_agent'],llm=llm
)

# Creating Tasks
task_breakdown = Task(
  config=tasks_config['task_breakdown'],
  agent=project_planning_agent
)

time_resource_estimation = Task(
  config=tasks_config['time_resource_estimation'],
  agent=estimation_agent
)

resource_allocation = Task(
  config=tasks_config['resource_allocation'],
  agent=resource_allocation_agent,
  output_pydantic=ProjectPlan # This is the structured output we want
)

# Creating Crew
crew = Crew(
  agents=[
    project_planning_agent,
    estimation_agent,
    resource_allocation_agent
  ],
  tasks=[
    task_breakdown,
    time_resource_estimation,
    resource_allocation
  ],
  verbose=True
)

project =  'RAG Application with Interactive UI'
industry = 'Artificial Intelligence / SaaS'
project_objectives= 'Build a Retrieval-Augmented Generation (RAG) application with an intuitive UI for enterprise knowledge retrieval and Q&A'
team_members= """
  - Sarah Lee (Project Manager)
  - Michael Chen (Machine Learning Engineer)
  - Priya Patel (Backend Engineer)
  - Alex Johnson (Frontend/UI Engineer)
  - Emily Davis (QA Engineer)"""
project_requirements= """
  - Design and implement a RAG pipeline integrating a Large Language Model (LLM) with a vector database (e.g., FAISS, Pinecone)
  - Enable ingestion and indexing of enterprise documents (PDFs, Word files, etc.)
  - Build a user-friendly web UI for users to upload documents, search, and ask natural language questions
  - Implement context retrieval: extract top-K relevant chunks from the vector store to enhance LLM responses
  - Ensure the UI supports chat-based interaction and rich responses (text, tables, code snippets)
  - Add user authentication and role-based access control
  - Optimize RAG performance for low-latency responses with batching and caching
  - Integrate observability features to monitor retrieval accuracy and response times
  - Support deployment on cloud infrastructure (AWS/GCP/Azure) with GPU-backed inference
  - Implement testing (unit and integration) and robust logging for production readiness"""


# Format the dictionary as Markdown for a better display in Jupyter Lab
formatted_output = f"""
**Project Type:** {project}

**Project Objectives:** {project_objectives}

**Industry:** {industry}

**Team Members:**
{team_members}
**Project Requirements:**
{project_requirements}
"""
# Display the formatted output as Markdown
# display(Markdown(formatted_output))


# ## Kicking off the crew

# In[ ]:


# The given Python dictionary
inputs = {
  'project_type': project,
  'project_objectives': project_objectives,
  'industry': industry,
  'team_members': team_members,
  'project_requirements': project_requirements
}

# Run the crew
result = crew.kickoff(
  inputs=inputs
)
#

if result and hasattr(result, 'pydantic') and result.pydantic:
    output = result.pydantic.dict()
else:
    output = str(result)
print(output)#
#






