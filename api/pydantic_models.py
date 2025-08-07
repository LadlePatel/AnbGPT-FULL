from typing import List, Optional
from pydantic import BaseModel, Field

class Message(BaseModel):
    role: str  # "human" or "ai"
    content: str

class QueryInput(BaseModel):
    question: str
    chat_sessionID: str = Field(default=None)  # type: ignore
    history: Optional[List[Message]] = []
    sources: List[str]  = []
