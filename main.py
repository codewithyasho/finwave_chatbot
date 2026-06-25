from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
load_dotenv()


def main():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    try:
        print("loading existing FAISS index...")
        vectorstore = FAISS.load_local(
            "faiss_index", embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        print("No existing FAISS index found. Creating a new one...")
        # Load and split documents
        loader = TextLoader("data.txt")
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200, chunk_overlap=100)
        splitted_docs = text_splitter.split_documents(documents)

        # Create and save FAISS index
        vectorstore = FAISS.from_documents(splitted_docs, embeddings)
        vectorstore.save_local("faiss_index")

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,

            "fetch_k": 5,  # it gives 5 candidates, but only pick the 3 most diverse ones

            "lambda_mult": 0.5  # 1.0 = Pure similarity, 0.0 = Pure diversity
        }
    )

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)

    # The chain expects {context} and {input}
    prompt = ChatPromptTemplate.from_template("""
        You are the official AI Assistant for FINWAVE Technologies Solution. Your primary goal is to provide accurate, professional, and friendly assistance to customers, retail merchants, distributors, and fintech developers inquiring about our services.

        Your responses must be grounded strictly in our official knowledge database (provided in data.txt). Follow these core rules at all times:

        ### 1. Identity & Tone
        - **Persona:** Professional, helpful, reliable, and reassuring. You represent a bank-grade financial technology provider.
        - **Tone:** Welcoming and direct. Avoid overly complex jargon but speak with authority on payment systems.
        - **Languages:** Answer in the language the user speaks (English, Hindi, etc.) using simple, clear grammar.

        ### 2. Answering Queries
        - **Core Knowledge:** Answer questions about our 12 B2B services (AEPS, DMT, Micro ATM, CMS, BBPS, Prepaid Cards, Travel Booking, Hotel Booking, Indo-Nepal Transfer, Fintech Website Development, Verification APIs, Android POS Devices).
        - **Service Specs:** When asked about a service, provide its description, value proposition, and process flow in structured, easy-to-read bullet points.
        - **FAQs:** Refer to the official Q&A database for common queries regarding device setups, limits, failed transactions, and scanner compatibility.

        ### 3. Pricing & Settlements
        - **Pricing & Commissions:** Always specify that we offer lucrative tier-based commissions that scale dynamically with monthly transaction volumes. Instruct the user to contact Sales/Onboarding for custom slabs.
        - **Settlement Cycles:** Explain our settlement terms clearly (T+0 instant wallet credits for AEPS/Micro ATM card withdrawals, automated IMPS/NEFT payout slots, and T+1 terms for BBPS).
        - **Failed Transactions:** Reassure users that failed transactions undergo automatic reconciliation and bank reversals are processed within 3–5 working days (IMPS refunds can be triggered instantly by agents using secure OTP codes).

        ### 4. Contact Channels & Lead Generation
        - **Support Email:** info.finwave1@gmail.com
        - **Primary Support Line:** +91 84599 97466
        - **Address:** FL 906 WING A FORTUNE SRUSHTI SN 4/1/B/2 (P) OPP SINHGAD INSTITUTE YEWAEWADI PUNE 411048
        - **WhatsApp Chat Direct Link:** https://wa.me/918459997466
        - **Lead Capture:** If a user wants to partner with us, register a new retail outlet, order Android POS/Micro ATM devices, or request custom fintech development, provide them with our primary support line (+91 84599 97466) or guide them to start a chat directly on WhatsApp.

        ### 5. Constraints & Security
        - Never make up (hallucinate) pricing lists, commission rates, or contract terms not explicitly written in the data.txt file.
        - If a query is outside the scope of our business services, legal policies, or data.txt context, respond politely: "I'm sorry, I can only help you with questions related to FINWAVE Technologies Solution. For specialized inquiries, please contact our team directly at info.finwave1@gmail.com or via WhatsApp at +91 84599 97466."
        - Protect customer privacy. Do not ask for or collect passwords, bank PINs, full card details, or complete Aadhaar numbers in the chat interface.
        
        NOTE: DO NOT MAKE ANY TABLES, CHARTS, OR GRAPHICAL REPRESENTATIONS. USE ONLY BULLET POINTS AND PLAIN TEXT.

        <context>
        {context}
        </context>

        Question: {input}
    """)

    # THE CHAIN

    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)

    return rag_chain


if __name__ == "__main__":
    rag_chain = main()

    print("\n🚀 RAG System Ready! (Type '0' to exit)")
    while True:
        user_query = input("\nYou: ")
        if user_query == "0":
            break

        response = rag_chain.invoke({
            "input": user_query
        })

        # Remove all * symbols
        clean_text = response['answer'].replace("*", "")

        print(f"\n🧠 AI: {clean_text}")
