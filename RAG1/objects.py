
from pydantic import BaseModel, Field

class Answer(BaseModel):
    answer: str = Field(
        description="The answer to the user's question, based on retrieved PDF context."
    )

    context: list[str] = Field(
        description="The retrieved context used to generate the answer."
    )
