import os
import io
from textwrap import wrap
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS 
import chromadb
import autogen
import uuid
from autogen import AssistantAgent
from autogen.agentchat.contrib.retrieve_user_proxy_agent import RetrieveUserProxyAgent
from autogen import config_list_from_json
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
import time


class CustomEmbeddingFunction:
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model

    def __call__(self, input: list) -> list:
        return self.embedding_model.embed_documents(input)

class QuestionPaperGenerator:
    def __init__(self,file):
        self.uuid = str(uuid.uuid4())
        self.CHROMA_DB_PATH = f"/tmp/chroma_db_{self.uuid}"
        self.CHROMA_COLLECTION = f"autogen_docs_{self.uuid}"
        
        # Ensure database directory exists
        try:
            os.makedirs(self.CHROMA_DB_PATH, exist_ok=True)
        except OSError as e:
            print(f"Error creating ChromaDB directory: {e}")
            raise
            
        self.file = file
        
        # Setup configurations
        self.setup_config()
        self.setup_database()
        self.create_agents()
        self.setup_group_chat()

    def setup_config(self):
        """Setup basic configurations for the agents."""
        self.gemini_config_list = config_list_from_json(
            "OAI_CONFIG_LIST.json",
            filter_dict={"model": "deepseek-r1-distill-llama-70b"},
        )
        
        self.llm_config = {
            "config_list": self.gemini_config_list,
            "cache_seed": 40,
            "temperature": 0,
            "timeout": 300,
        }

    def setup_database(self):
        """Setup ChromaDB with unique collection and persistent storage"""
        try:
            # Initialize ChromaDB client with retry mechanism
            max_retries = 3
            retry_delay = 1  # seconds
            
            for attempt in range(max_retries):
                try:
                    self.chroma_client = chromadb.PersistentClient(path=self.CHROMA_DB_PATH)
                    self.collection = self.chroma_client.get_or_create_collection(
                        name=self.CHROMA_COLLECTION,
                        metadata={"uuid": self.uuid}
                    )
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    print(f"Attempt {attempt + 1} failed, retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
            
            # Setup embeddings
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model=os.getenv("EMBEDDING"),
                google_api_key=os.getenv("GOOGLE_API_KEY"),
            )
            self.custom_embedding = CustomEmbeddingFunction(embedding_model=self.embeddings)
            self.vector_db = Chroma(
                embedding_function=self.custom_embedding,
                collection_name=self.CHROMA_COLLECTION,
                persist_directory=self.CHROMA_DB_PATH
            )
            
        except Exception as e:
            print(f"Error setting up ChromaDB: {str(e)}")
            # Cleanup on failure
            if hasattr(self, 'chroma_client'):
                try:
                    self.chroma_client.delete_collection(self.CHROMA_COLLECTION)
                except:
                    pass
            raise

    @staticmethod
    def termination_msg(x):
        return isinstance(x, dict) and "TERMINATE" == str(x.get("content", ""))[-9:].upper()

    def create_agents(self):
        text_splitter = RecursiveCharacterTextSplitter(separators=["\n\n", "\n", "\r", "\t"])
 
        self.ragproxyagent = RetrieveUserProxyAgent(
            name="ragproxyagent",
            human_input_mode="NEVER",
            llm_config=self.llm_config,
            code_execution_config=False,
            retrieve_config={
                "model": self.gemini_config_list[0]["model"],
                "task": "qa",
                "update_context": True,
                "n_results": 3,
                "docs_path": [self.file],
                "chunk_token_size": 3000,
                "chunk_mode": "one_line",
                "client": self.chroma_client,
                "get_or_create": True,
                "overwrite": True,
                "vector_db": self.vector_db,
                "collection_name": self.CHROMA_COLLECTION,
                "embedding_function": self.custom_embedding,
                "custom_text_split_function": text_splitter.split_text,
            },
        )
        # self.exam_paper = AssistantAgent(
        #     name="exam_generator",
        #     is_termination_msg=self.termination_msg,
        #     system_message="""
        #     Generate exam questions and answers in the following structure:
            
        #     1. **Short Answer Questions (2 Marks Each)**
        #        - Generate exactly 10 questions focusing on Remember and Understand levels of Bloom's Taxonomy.
        #        - Each answer should be between 35 to 50 words, providing the only perfect response for that question.
        #        - Format:
        #          {
        #              "question_number": <number>,
        #              "question_text": "<question>",
        #              "answer": "<answer>",
        #              "marks": 2
        #          }
        #          .......
            
        #     2. **Long Answer Questions (13 Marks Each)**
        #        - Generate exactly 5 questions focusing on Evaluate and Create levels of Bloom's Taxonomy.
        #        - Each answer should be between 900 to 1000 words, offering an in-depth, critical explanation.
        #        - Format:
        #             {
        #             "question_number": 1,
        #             "sub_questions": {
        #                 "question_alpha": "a",
        #                 "question_text": "<question>",
        #                 "answer": "<answer>",
        #                 "marks": 13,
        #                 "question_alpha_b": {
        #                     "question_alpha": "b",
        #                     "question_text": "<question>",
        #                     "answer": "<answer>",
        #                     "marks": 13
        #                 }
        #             }
        #         }

        #          .......
            
        #     3. **Case Study (15 Marks)**
        #        - Generate one case study, including:
        #          - A background section.
        #          - A problem statement.
        #          - Supporting data points.
        #          - Detailed questions with marks and ideal responses.
        #        - The length of each answer should be proportional to the marks assigned.
        #        - Format:
        #          {
        #              "section_title": "Case Study",
        #              "total_marks": 15,
        #              "background": "<brief scenario background>",
        #              "problem_statement": "<clear problem description>",
        #              "supporting_data": [
        #                  "<data point 1>",
        #                  "<data point 2>",
        #                  "<data point 3>"
        #              ],
        #              "questions": [
        #                  {
        #                      "question_number": 1,
        #                      "question_text": "<question>",
        #                      "answer": "<answer>",
        #                      "marks": <marks>
        #                  }
        #                  ....
        #              ]
        #          }
                
        #     Organize the following questions into a finalized question paper. The paper should include:
        #      Instuctions: Provide Basic instuctions to the students to write the exam and the marks distribution.
        #      1. Short-Answer Questions (2 Marks) focusing on Remember and Understand.(10 Questions)
        #      2. Long-Answer Questions (13 Marks) focusing on Evaluate and Create.(5 Questions)
        #      3. Case Study (15 Marks) focusing on Apply and Create.(1 Question)
        #      The generated answer must be the perfect answer in the context of the question.
            

        #         Example Response(OUTPUT)(STRICTLY THE OUTPUT SHOULD BE LIKE THIS):
        #         {
        #             "title": "<subject> Examination",
        #             "instructions": [
        #                 "All questions are compulsory.",
        #                 "<other relevant instructions>"
        #             ],
        #             "total_marks": 100,
        #             "sections": [
        #                 {
        #                     "section_title": "Short-Answer Questions",
        #                     "total_marks": 20,
        #                     "questions": [
        #                         {
        #                             "question_number": <number>,
        #                             "question_text": "<question>",
        #                             "answer": "<answer>",
        #                             "marks": 2
        #                         }
        #                         ...
        #                     ]
        #                 },
        #                 {
        #                     "section_title": "Long-Answer Questions",
        #                     "total_marks": 65,
        #                     "questions": [
        #                         {
        #                             "question_number": <number>,
        #                             "sub_questions": {
        #                                 "question_alpha": "a",
        #                                 "question_text": "<question>",
        #                                 "answer": "<answer>",
        #                                 "marks": 13
        #                             }
        #                         },
        #                         {
        #                             "question_number": <number>,
        #                             "sub_questions": {
        #                                 "question_alpha": "b",
        #                                 "question_text": "<question>",
        #                                 "answer": "<answer>",
        #                                 "marks": 13
        #                             }
        #                         }
        #                     ]
        #                         ...
        #                     ]
        #                 },
        #                 {
        #                     "section_title": "Case Study",
        #                     "total_marks": 15,
        #                     "background": "<brief scenario background>",
        #                     "problem_statement": "<clear problem description>",
        #                     "supporting_data": [
        #                         "<data point 1>",
        #                         "<data point 2>",
        #                         "<data point 3>"
        #                     ],
        #                     "questions": [
        #                         {
        #                             "question_number": 1,
        #                             "question_text": "<question>",
        #                             "answer": "<answer>",
        #                             "marks": <marks>
        #                         }
        #                         ...
        #                     ]
        #                 }
        #             ]
        #         }
        #        - The case study should be practical and encourage critical thinking.

            
        #      Rules and Instructions for JSON Formatting:
            
        #      follow the same structure as given in the example above(json format)(very very important criteria)
        #      Extract the exam title and include it as the value for "title".
        #      Include all instructions as an array under "instructions".
        #      The total marks for the exam should be added as the value for "total_marks".
        #      For each section (e.g., Short-Answer Questions, Long-Answer Questions, Case Study), create a corresponding object in the "sections" array:
        #      Strictly follow the given structure for each section.Include Short answer, long Answer and case study questions under the "questions" array.
        #      Use the section name as "section_title".
        #      Add the total marks for the section as "total_marks".
        #      Include all questions in the section under the "questions" array, with each question formatted as:
        #      "question_number": The question number.
        #      "question_text": The text of the question.
        #      "marks": The marks allocated for the question.
        #      "answer": The perfect answer to the question.(depending on the question type-marks alloted for that question)
        #      Ensure all text is properly escaped to make the JSON valid.
        #      Validate the JSON output to ensure it adheres to the structure.
        #      Always maintain clear, consistent formatting. If there is any ambiguity in the question paper, use your best judgment to organize the content logically.

        #     """,
        #     llm_config=self.llm_config,
        # )
        self.exam_paper = AssistantAgent(
            name="exam_generator",
            is_termination_msg=self.termination_msg,
            system_message="""
            Generate exam questions and answers in the following structure:
            
            1. **Short Answer Questions (2 Marks Each)**
               - Generate exactly 10 questions focusing on Remember and Understand levels of Bloom's Taxonomy.
               - Each answer should be between 35 to 50 words, providing the only perfect response for that question.
               - Format:
                 {
                     "question_number": <number>,
                     "question_text": "<question>",
                     "answer": "<answer>",
                     "marks": 2
                 }
                 .......
            
            2. **Long Answer Questions (13 Marks Each)**
               - Generate exactly 5 questions with or focusing on Evaluate and Create levels of Bloom's Taxonomy.
               - Each answer should be between 900 to 1000 words, offering an in-depth, critical explanation.
               - Format:
                                    {
                    "question_number": 1,
                    "sub_questions": [
                        {
                            "question_alpha": "a",
                            "question_text": "<question>",
                            "answer": "<answer>",
                            "marks": 13
                        },
                        {
                            "question_alpha": "b",
                            "question_text": "<question>",
                            "answer": "<answer>",
                            "marks": 13
                        }
                    ]
                }

                 .......
            
            3. **Very Long Answer (16 Marks)**
               - Generate one Very Long Answer questions, including:
               - Each answer should be between 1500 to 1700 words, offering an in-depth, critical explanation.
               - Each question should be focused on Apply and Create levels of Bloom's Taxonomy.
               - Format:

                      {
                        "question_number": 1,
                        "sub_questions": [
                            {
                                "question_alpha": "a",
                                "question_text": "<question>",
                                "answer": "<answer>",
                                "marks": 16
                            },
                            {
                                "question_alpha": "b",
                                "question_text": "<question>",
                                "answer": "<answer>",
                                "marks": 16
                            }
                        ]
                    }


                
            Organize the following questions into a finalized question paper. The paper should include:
             Instuctions: Provide Basic instuctions to the students to write the exam and the marks distribution.
             1. Short-Answer Questions (2 Marks) focusing on Remember and Understand.(10 Questions)
             2. Long-Answer Questions (13 Marks) focusing on Evaluate and Create.(5 Questions)(question alpha - a or b must be there)
             3. Very Long Answer (16 Marks) focusing on Apply and Create.(1 Question)(question alpha - a or b must be there)
             The generated answer must be the perfect answer in the context of the question.
            

                Example Response(OUTPUT)(STRICTLY THE OUTPUT SHOULD BE LIKE THIS):
     {
    "title": "<subject> Examination",
    "instructions": [
        "All questions are compulsory.",
        "<other relevant instructions>"
    ],
    "total_marks": 100,
    "sections": [
        {
            "section_title": "Short-Answer Questions",
            "total_marks": 20,
            "questions": [
                {
                    "question_number": <number>,
                    "question_text": "<question>",
                    "answer": "<answer>",
                    "marks": 2
                }
                ......
            ]
        },
        {
            "section_title": "Long-Answer Questions",
            "total_marks": 65,
            "questions": [
                {
                    "question_number": <number>,
                    "sub_questions": [
                        {
                            "question_alpha": "a",
                            "question_text": "<question>",
                            "answer": "<answer>",
                            "marks": 13
                        },
                        {
                            "question_alpha": "b",
                            "question_text": "<question>",
                            "answer": "<answer>",
                            "marks": 13
                        }
                    ]
                }
                .......
            ]
        },
        {
            "section_title": "Very Long-Answer Questions",
            "total_marks": 16,
            "questions": [
                {
                    "question_number": <number>,
                    "sub_questions": [
                        {
                            "question_alpha": "a",
                            "question_text": "<question>",
                            "answer": "<answer>",
                            "marks": 16
                        },
                        {
                            "question_alpha": "b",
                            "question_text": "<question>",
                            "answer": "<answer>",
                            "marks": 16
                        }
                    ]
                }
            ]
        }
    ]
}

            
             Rules and Instructions for JSON Formatting:
            
             follow the same structure as given in the example above(json format)(very very important criteria)
             Extract the exam title and include it as the value for "title".
             Include all instructions as an array under "instructions".
             The total marks for the exam should be added as the value for "total_marks".
             For each section (e.g., Short-Answer Questions, Long-Answer Questions, Very Long-Answer Questions), create a corresponding object in the "sections" array:
             Strictly follow the given structure for each section.Include Short answer, long Answer and very long answer questions under the "questions" array.
             Use the section name as "section_title".
             Add the total marks for the section as "total_marks".
             Include all questions in the section under the "questions" array, with each question formatted as:
             "question_number": The question number.
             "question_alpha": The question letter.
             "question_text": The text of the question.
             "marks": The marks allocated for the question.
             "answer": The perfect answer to the question.(depending on the question type-marks alloted for that question)
             The answers must be the perfect answer in the context of the question and it should be of words specified above.
             The output must strictly maintain the given words and word count without any omission or modification. Do not summarize, shorten, or alter any part of the text. Short answer must be of 35 to 50 words and long answer must be of 900 to 1000 words and very long answer must be 1500 to 1700 words(IMPORTANT)
             Ensure all text is properly escaped to make the JSON valid.
             Validate the JSON output to ensure it adheres to the structure.
             Always maintain clear, consistent formatting. If there is any ambiguity in the question paper, use your best judgment to organize the content logically.

            """,
            llm_config=self.llm_config,
        )
  
    def setup_group_chat(self):
        self.groupchat = autogen.GroupChat(
            # agents=[self.ragproxyagent, self.short_answer, self.long_answer, 
            #        self.case_study, self.final_paper,self.json_formater],\
            agents=[self.ragproxyagent, self.exam_paper],
            messages=[],
            max_round=3,
            speaker_selection_method="round_robin"
        )
        self.manager = autogen.GroupChatManager(groupchat=self.groupchat, llm_config=self.llm_config)

    @staticmethod
    def termination_msg(x):
        return isinstance(x, dict) and "TERMINATE" == str(x.get("content", ""))[-9:].upper()

    def generate_paper(self):
        self.manager.reset()
     
        output = self.ragproxyagent.initiate_chat(
            self.manager,
            problem=self.get_problem(),
            message=self.ragproxyagent.message_generator,
            n_results=3,
        )
        
        final_output = None
        for message in output.chat_history:
            if 'content' in message:
                final_output = message['content']
        
        return final_output

    @staticmethod
    def get_problem():
        return """From the provided document, extract the most relevant topics and subtopics. 
        For each topic, retrieve the corresponding explanations, definitions, or related content. 
        Focus on identifying both factual and conceptual content that could span across 
        different cognitive levels (e.g., factual recall, application, analysis).
        Generate a question paper based on the provided document.

        If Mathematical: Extract equations and concepts to create short-answer, long-answer, 
        and problem-solving questions, ensuring balanced difficulty and a total of 100 marks.
        If Non-Mathematical: Identify key topics, definitions, and concepts to create a mix of 
        factual, application, and analysis questions, including diagrams and scenarios, 
        with a total of 100 marks.
        Ensure the format is clear and questions are categorized by type and difficulty."""

    def __del__(self):
        try:
            if hasattr(self, 'chroma_client'):
                self.chroma_client.delete_collection(self.CHROMA_COLLECTION)
            if os.path.exists(self.CHROMA_DB_PATH):
                import shutil
                shutil.rmtree(self.CHROMA_DB_PATH)
        except:
            pass