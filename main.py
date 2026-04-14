"""
Lightweight LLM Chatbot with Database and Wikipedia Integration
Optimized for low-spec systems like Dell Inspiron 3543
"""

import sqlite3
import json
from typing import List, Dict, Optional
import re

# Install required packages:
# pip install langchain-community wikipedia

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

class DatabaseManager:
    """Manages SQLite database operations"""
    
    def __init__(self, db_path: str = "chatbot_database.db"):
        self.db_path = db_path
        self.connection = None
        self.initialize_database()
    
    def initialize_database(self):
        """Create and populate database with sample data"""
        self.connection = sqlite3.connect(self.db_path)
        cursor = self.connection.cursor()
        
        # Create colleges table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS colleges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                city TEXT NOT NULL,
                province TEXT NOT NULL,
                programs TEXT,
                tuition_range TEXT,
                website TEXT
            )
        """)
        
        # Check if data already exists
        cursor.execute("SELECT COUNT(*) FROM colleges")
        if cursor.fetchone()[0] == 0:
            # Pre-populate with sample data
            sample_colleges = [
                ("University of Toronto", "Toronto", "Ontario", 
                 "Engineering, Medicine, Business, Arts", "$6,000-$15,000", "utoronto.ca"),
                ("York University", "Toronto", "Ontario",
                 "Business, Law, Engineering, Liberal Arts", "$7,000-$12,000", "yorku.ca"),
                ("Ryerson University", "Toronto", "Ontario",
                 "Engineering, Media, Business, Architecture", "$7,500-$13,000", "ryerson.ca"),
                ("Seneca College", "Toronto", "Ontario",
                 "Technology, Aviation, Business, Health", "$5,000-$9,000", "senecacollege.ca"),
                ("Humber College", "Toronto", "Ontario",
                 "Media, Business, Technology, Hospitality", "$5,500-$9,500", "humber.ca"),
                ("McMaster University", "Hamilton", "Ontario",
                 "Engineering, Health Sciences, Business", "$6,500-$14,000", "mcmaster.ca"),
                ("University of Waterloo", "Waterloo", "Ontario",
                 "Engineering, Computer Science, Mathematics", "$7,000-$15,000", "uwaterloo.ca"),
            ]
            
            cursor.executemany("""
                INSERT INTO colleges (name, city, province, programs, tuition_range, website)
                VALUES (?, ?, ?, ?, ?, ?)
            """, sample_colleges)
            
            self.connection.commit()
            print("✓ Database initialized with sample data!")
    
    def query_colleges(self, city: str = None, province: str = None, 
                       program: str = None) -> List[Dict]:
        """Query colleges based on filters"""
        cursor = self.connection.cursor()
        
        query = "SELECT * FROM colleges WHERE 1=1"
        params = []
        
        if city:
            query += " AND LOWER(city) LIKE ?"
            params.append(f"%{city.lower()}%")
        
        if province:
            query += " AND LOWER(province) LIKE ?"
            params.append(f"%{province.lower()}%")
        
        if program:
            query += " AND LOWER(programs) LIKE ?"
            params.append(f"%{program.lower()}%")
        
        cursor.execute(query, params)
        columns = [description[0] for description in cursor.description]
        results = cursor.fetchall()
        
        return [dict(zip(columns, row)) for row in results]
    
    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()


class IntentDetector:
    """Detects user intent to determine appropriate response strategy"""
    
    # Specific phrases that indicate database search
    SEARCH_PHRASES = [
        r'\b(find|search|show|list|get|give me|display)\s+(me\s+)?(colleges?|universities|schools)',
        r'\b(colleges?|universities|schools)\s+in\b',
        r'\bwhat\s+(colleges?|universities|schools)',
        r'\bany\s+(colleges?|universities|schools)',
        r'\blooking\s+for\s+(colleges?|universities|schools)',
    ]
    
    # Known locations in database
    KNOWN_LOCATIONS = ['toronto', 'ontario', 'hamilton', 'waterloo']
    
    @classmethod
    def needs_database_search(cls, user_input: str) -> bool:
        """Determine if user explicitly wants to search the database"""
        user_input_lower = user_input.lower()
        
        # Check for explicit search phrases
        for pattern in cls.SEARCH_PHRASES:
            if re.search(pattern, user_input_lower):
                return True
        
        return False
    
    @classmethod
    def extract_query_params(cls, user_input: str) -> Dict[str, str]:
        """Extract query parameters from user input"""
        params = {}
        user_input_lower = user_input.lower()
        
        # Extract city
        for location in cls.KNOWN_LOCATIONS:
            if location in user_input_lower and location not in ['ontario']:
                params['city'] = location.title()
                break
        
        # Extract province
        if 'ontario' in user_input_lower:
            params['province'] = 'Ontario'
        
        # Extract program keywords
        program_keywords = ['engineering', 'business', 'medicine', 'arts', 'science', 
                          'technology', 'law', 'health', 'media', 'computer']
        for program in program_keywords:
            if program in user_input_lower:
                params['program'] = program
                break
        
        return params


class SimpleLLM:
    """
    Simplified LLM interface using basic rule-based responses
    For production, integrate with actual models (Ollama, llama.cpp, etc.)
    """
    
    def __init__(self, model_name: str = "tinyllama"):
        self.model_name = model_name
        print(f"✓ Initializing conversational AI...")
        print("  (Currently using rule-based responses)")
        print("\n  For production LLM integration:")
        print("  1. Install Ollama: https://ollama.ai")
        print("  2. Run: ollama pull tinyllama")
        print("  3. Uncomment LLM code in SimpleLLM class\n")
        
    def generate_response(self, user_input: str, context: str = None) -> str:
        """
        Generate response - currently rule-based, ready for LLM integration
        """
        user_input_lower = user_input.lower()
        
        # If we have database/Wikipedia context, format it nicely
        if context:
            return self._format_contextual_response(user_input, context)
        
        # General conversation responses
        if any(greeting in user_input_lower for greeting in ['hello', 'hi', 'hey', 'greetings']):
            return ("Hello! I'm here to help you find colleges and universities, "
                   "or answer any questions you might have. How can I assist you today?")
        
        if any(q in user_input_lower for q in ['how are you', 'how do you do']):
            return ("I'm functioning well, thank you! I'm ready to help you search for colleges "
                   "or answer your questions. What would you like to know?")
        
        if any(q in user_input_lower for q in ['what can you do', 'how can you help', 'what do you do']):
            return ("I can help you in several ways:\n\n"
                   "1. 🎓 Search for colleges and universities in our database\n"
                   "   (Try: 'Find colleges in Toronto' or 'Show me engineering schools')\n\n"
                   "2. 💡 Answer questions using Wikipedia\n"
                   "   (Try: 'What is machine learning?' or 'Tell me about Python programming')\n\n"
                   "3. 💬 Have general conversations and provide information\n\n"
                   "What would you like to explore?")
        
        if 'your name' in user_input_lower or 'who are you' in user_input_lower:
            return ("I'm an AI chatbot assistant designed to help you find educational institutions "
                   "and answer your questions. I have access to a college database and Wikipedia "
                   "to provide you with helpful information!")
        
        if any(thanks in user_input_lower for thanks in ['thank', 'thanks', 'appreciate']):
            return "You're welcome! Feel free to ask if you need anything else."
        
        # If unclear, offer guidance
        return ("I'm here to help! You can:\n"
               "• Ask me to search for colleges (e.g., 'Find colleges in Toronto')\n"
               "• Ask me questions about various topics\n"
               "• Have a conversation with me\n\n"
               "What would you like to know?")
    
    def _format_contextual_response(self, user_input: str, context: str) -> str:
        """Format response when we have context from DB or Wikipedia"""
        # This is where the actual LLM would rewrite the information naturally
        # For now, just return the context with a friendly intro
        
        if "Found" in context and "college" in context.lower():
            intro = "Great! I found some colleges for you. Here's what I have:\n\n"
        elif "Wikipedia" in context:
            intro = "I found some information that might help:\n\n"
        else:
            intro = "Here's what I found:\n\n"
        
        return intro + context
    
    # PRODUCTION LLM INTEGRATION (Uncomment when ready):
    """
    def generate_response_with_ollama(self, user_input: str, context: str = None):
        import ollama
        
        if context:
            prompt = f'''Context: {context}

User question: {user_input}

Please provide a helpful, friendly response based on the context above. 
Rewrite the information in a natural, conversational way.'''
        else:
            prompt = user_input
        
        response = ollama.generate(
            model='tinyllama',  # or 'phi3' or 'llama3.2'
            prompt=prompt
        )
        return response['response']
    """


class Chatbot:
    """Main chatbot orchestrator"""
    
    def __init__(self):
        self.db_manager = DatabaseManager()
        self.llm = SimpleLLM()
        
        # Initialize Wikipedia tool
        try:
            wikipedia_api = WikipediaAPIWrapper(
                top_k_results=2,
                doc_content_chars_max=500
            )
            self.wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_api)
            print("✓ Wikipedia tool ready")
        except Exception as e:
            print(f"⚠ Wikipedia tool unavailable: {e}")
            self.wikipedia_tool = None
        
        print("\n" + "="*60)
        print("Ready to chat! Type 'quit' or 'exit' to end.")
        print("="*60 + "\n")
    
    def format_database_results(self, results: List[Dict]) -> str:
        """Format database results into readable text"""
        if not results:
            return None
        
        formatted = f"I found {len(results)} {'college' if len(results) == 1 else 'colleges'}:\n\n"
        for idx, college in enumerate(results, 1):
            formatted += f"{idx}. {college['name']}\n"
            formatted += f"   📍 {college['city']}, {college['province']}\n"
            formatted += f"   📚 Programs: {college['programs']}\n"
            formatted += f"   💰 Tuition: {college['tuition_range']}\n"
            formatted += f"   🌐 {college['website']}\n\n"
        
        return formatted
    
    def process_query(self, user_input: str) -> str:
        """Process user query through the pipeline"""
        
        # Step 1: Check if this is a specific database search request
        if IntentDetector.needs_database_search(user_input):
            print("  → Searching database...")
            
            # Extract query parameters
            params = IntentDetector.extract_query_params(user_input)
            
            # Query database
            results = self.db_manager.query_colleges(**params)
            
            if results:
                # Format and return results with LLM response
                db_context = self.format_database_results(results)
                response = self.llm.generate_response(user_input, context=db_context)
                return response
            else:
                # No results found
                return ("I couldn't find any colleges matching your criteria in my database. "
                       "My current database covers colleges in Ontario, Canada. "
                       "Would you like to try a different search, or ask me something else?")
        
        # Step 2: Try to respond with LLM first
        try:
            response = self.llm.generate_response(user_input)
            
            # If the response suggests searching, let the user know about database
            if "I don't know" in response or "I'm not sure" in response:
                if self.wikipedia_tool:
                    print("  → Consulting Wikipedia...")
                    return self.search_wikipedia(user_input)
            
            return response
            
        except Exception as e:
            print(f"  ⚠ Error: {e}")
            return "I encountered an error. Could you rephrase your question?"
    
    def search_wikipedia(self, user_input: str) -> str:
        """Search Wikipedia for information"""
        try:
            wiki_result = self.wikipedia_tool.run(user_input)
            context = f"Wikipedia information:\n\n{wiki_result}"
            response = self.llm.generate_response(user_input, context=context)
            return response
        except Exception as e:
            return (f"I couldn't find information on that topic. "
                   f"Is there something else I can help you with?")
    
    def chat(self):
        """Main chat loop"""
        print("CHATBOT: Hello! I'm your AI assistant. I can help you find colleges")
        print("         and answer your questions. What would you like to know?\n")
        
        while True:
            try:
                user_input = input("YOU: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
                    print("\nCHATBOT: Goodbye! Have a wonderful day! 👋")
                    break
                
                response = self.process_query(user_input)
                print(f"\nCHATBOT: {response}\n")
                
            except KeyboardInterrupt:
                print("\n\nCHATBOT: Goodbye! 👋")
                break
            except Exception as e:
                print(f"\n⚠ Error: {str(e)}\n")
    
    def cleanup(self):
        """Cleanup resources"""
        self.db_manager.close()


def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("  🤖 Lightweight LLM Chatbot System")
    print("="*60 + "\n")
    
    chatbot = Chatbot()
    
    try:
        chatbot.chat()
    finally:
        chatbot.cleanup()


if __name__ == "__main__":
    main()


"""
===============================================================================
SETUP INSTRUCTIONS
===============================================================================

1. BASIC SETUP (Current - Rule-based responses):
   pip install langchain-community wikipedia

2. PRODUCTION LLM SETUP (For natural conversations):

   OPTION A - Ollama (RECOMMENDED for your Dell Inspiron 3543):
   --------------------------------------------------------
   # Install Ollama from https://ollama.ai/download
   
   # Pull a lightweight model:
   ollama pull tinyllama      # 637MB - Best for low-spec
   # OR
   ollama pull phi3           # 2.2GB - Better quality
   # OR  
   ollama pull llama3.2:1b    # 1.3GB - Latest, balanced
   
   # Install Python package:
   pip install ollama
   
   # Uncomment the ollama code in SimpleLLM class and use:
   # generate_response_with_ollama() instead of generate_response()

   OPTION B - llama.cpp:
   ---------------------
   pip install llama-cpp-python
   # Download GGUF model from HuggingFace
   # Use Llama class to load model

===============================================================================
USAGE EXAMPLES
===============================================================================

GENERAL CONVERSATION:
- "Hello!"
- "How can you help me?"
- "What can you do?"
- "Tell me about artificial intelligence"

DATABASE SEARCHES (Specific phrases):
- "Find colleges in Toronto"
- "Search for universities in Ontario"
- "Show me engineering schools"
- "List colleges in Waterloo"
- "Any universities with business programs?"

WIKIPEDIA QUERIES:
- "What is machine learning?"
- "Tell me about Python programming"
- "What is quantum computing?"

===============================================================================
CUSTOMIZATION
===============================================================================

1. ADD MORE COLLEGES:
   Edit sample_colleges list in DatabaseManager.initialize_database()

2. ADD MORE SEARCH KEYWORDS:
   Edit SEARCH_PHRASES in IntentDetector class

3. ADD MORE LOCATIONS:
   Edit KNOWN_LOCATIONS in IntentDetector class

4. IMPROVE RESPONSES:
   Integrate actual LLM using Ollama code in SimpleLLM class

===============================================================================
"""