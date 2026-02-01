"""
LLM handler for POE API (OpenAI-compatible)
Runtime only - handles chat completions with retrieved context
"""
from typing import List, Dict, Generator, Optional
import logging
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMHandler:
    """Handles interactions with LLM via POE API"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash-exp", 
                 temperature: float = 0.7, max_output_tokens: int = 2048):
        """
        Initialize LLM handler
        
        Args:
            api_key: POE API key
            model_name: Name of the model (e.g., "gemini-2.0-flash-exp", "claude-3.5-sonnet")
            temperature: Temperature for generation (0.0 - 1.0)
            max_output_tokens: Maximum tokens in response
        """
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_output_tokens
        
        # Configure OpenAI client for POE
        try:
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://api.poe.com/v1",
            )
            logger.info(f"✅ Initialized POE LLM: {model_name}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize LLM: {str(e)}")
            raise
    
    def generate_response(self, prompt: str, context: str = None, 
                         chat_history: List[Dict] = None,
                         include_sources: bool = True) -> str:
        """
        Generate response from LLM
        
        Args:
            prompt: User prompt/question
            context: Retrieved context from documents
            chat_history: Previous chat messages
            include_sources: Whether to include source references in system prompt
            
        Returns:
            Generated response text
        """
        try:
            # Build messages array
            messages = self._build_messages(prompt, context, chat_history, include_sources)
            
            # Validate message length
            if not self._validate_message_length(messages):
                logger.warning("⚠️ Messages too long, truncating context...")
                # Try with shorter context
                if context:
                    context = context[:5000]  # Truncate context
                    messages = self._build_messages(prompt, context, chat_history, include_sources)
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            
            result = response.choices[0].message.content
            logger.info(f"✅ Generated response ({len(result)} chars)")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error generating response: {str(e)}")
            return f"عذراً، حدث خطأ في توليد الإجابة: {str(e)}"
    
    def generate_response_stream(self, prompt: str, context: str = None, 
                                chat_history: List[Dict] = None,
                                include_sources: bool = True) -> Generator[str, None, None]:
        """
        Generate streaming response from LLM
        
        Args:
            prompt: User prompt/question
            context: Retrieved context from documents
            chat_history: Previous chat messages
            include_sources: Whether to include source references
            
        Yields:
            Response text chunks
        """
        try:
            messages = self._build_messages(prompt, context, chat_history, include_sources)
            
            # Validate message length
            if not self._validate_message_length(messages):
                logger.warning("⚠️ Messages too long, truncating context...")
                if context:
                    context = context[:5000]
                    messages = self._build_messages(prompt, context, chat_history, include_sources)
            
            # Streaming response
            stream = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
            logger.info("✅ Completed streaming response")
                    
        except Exception as e:
            logger.error(f"❌ Error in streaming response: {str(e)}")
            yield f"عذراً، حدث خطأ: {str(e)}"
    
    def _build_messages(self, prompt: str, context: str = None, 
                       chat_history: List[Dict] = None,
                       include_sources: bool = True) -> List[Dict[str, str]]:
        """
        Build messages array for chat completion
        
        Args:
            prompt: User prompt
            context: Retrieved context from documents
            chat_history: Previous chat messages
            include_sources: Whether to mention sources in system prompt
            
        Returns:
            List of message dictionaries
        """
        messages = []
        
        # System message with instructions and context
        system_content = self._build_system_prompt(context, include_sources)
        
        messages.append({
            "role": "system",
            "content": system_content
        })
        
        # Add chat history (last 10 messages to avoid token limit)
        if chat_history and len(chat_history) > 0:
            for msg in chat_history[-10:]:
                if msg.get("role") and msg.get("content"):
                    messages.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })
        
        # Add current user message
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        return messages
    
    def _build_system_prompt(self, context: str = None, 
                            include_sources: bool = True) -> str:
        """
        Build system prompt with instructions and context
        
        Args:
            context: Retrieved document context
            include_sources: Whether to instruct model to cite sources
            
        Returns:
            System prompt string
        """
        # Base instructions in Arabic
        system_content = (
            "أنت مساعد ذكي متخصص في الإجابة على الأسئلة بناءً على المستندات المقدمة.\n\n"
            "قواعد الإجابة:\n"
            "1. استخدم فقط المعلومات من السياق المقدم للإجابة\n"
            "2. إذا لم تجد الإجابة في السياق، قل ذلك بوضوح ولا تخمن\n"
            "3. اجعل إجاباتك واضحة ومنظمة ومختصرة ومباشرة\n"
            "4. استخدم اللغة العربية الفصحى بأسلوب طبيعي وسلس\n"
            "5. إذا كان السؤال غير واضح أو غامض، اطلب التوضيح\n"
            "6. لا تكرر السؤال في الإجابة، أجب مباشرة\n"
        )
        
        if include_sources:
            system_content += (
                "7. عند الإجابة، اذكر المصدر (اسم الملف) إذا كان متاحاً في السياق\n"
                "8. إذا كانت الإجابة من عدة مصادر، اذكرها جميعاً\n"
            )
        
        # Add context if provided
        if context:
            system_content += (
                f"\n{'='*60}\n"
                f"السياق من المستندات:\n"
                f"{'='*60}\n"
                f"{context}\n"
                f"{'='*60}\n\n"
                "استخدم المعلومات أعلاه فقط للإجابة على أسئلة المستخدم."
            )
        else:
            system_content += (
                "\n⚠️ تنبيه: لم يتم توفير سياق. "
                "إذا سألك المستخدم عن معلومات محددة، أخبره أنك بحاجة إلى مستندات للإجابة."
            )
        
        return system_content
    
    def _validate_message_length(self, messages: List[Dict]) -> bool:
        """
        Validate that messages don't exceed token limit
        
        Args:
            messages: List of messages
            
        Returns:
            True if valid, False otherwise
        """
        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        estimated_tokens = self._estimate_tokens(str(total_chars))
        
        # Keep 20% buffer for safety
        # Most models support 8k-32k context, we'll be conservative
        max_input_tokens = 8000
        
        if estimated_tokens > max_input_tokens:
            logger.warning(
                f"⚠️ Messages too long: ~{estimated_tokens} tokens "
                f"(max: {max_input_tokens})"
            )
            return False
        
        return True
    
    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text
        
        Args:
            text: Input text
            
        Returns:
            Estimated token count
        """
        # Rough estimation for Arabic/multilingual:
        # ~3-4 characters per token on average
        return len(text) // 3
    
    def generate_with_retrieved_docs(self, prompt: str, 
                                    documents: List, 
                                    chat_history: List[Dict] = None) -> str:
        """
        Generate response using retrieved documents from vector store
        
        Args:
            prompt: User question
            documents: Retrieved documents from similarity search (List[Document])
            chat_history: Previous chat messages
            
        Returns:
            Generated response
        """
        try:
            if not documents:
                return "عذراً، لم أجد معلومات ذات صلة بسؤالك في المستندات المتاحة."
            
            # Build context from documents
            context = self._build_context_from_docs(documents)
            
            # Generate response
            return self.generate_response(
                prompt=prompt,
                context=context,
                chat_history=chat_history,
                include_sources=True
            )
            
        except Exception as e:
            logger.error(f"❌ Error in generate_with_retrieved_docs: {str(e)}")
            return f"عذراً، حدث خطأ: {str(e)}"
    
    def generate_with_retrieved_docs_stream(self, prompt: str, 
                                           documents: List, 
                                           chat_history: List[Dict] = None) -> Generator[str, None, None]:
        """
        Generate streaming response using retrieved documents
        
        Args:
            prompt: User question
            documents: Retrieved documents from similarity search
            chat_history: Previous chat messages
            
        Yields:
            Response text chunks
        """
        try:
            if not documents:
                yield "عذراً، لم أجد معلومات ذات صلة بسؤالك في المستندات المتاحة."
                return
            
            # Build context from documents
            context = self._build_context_from_docs(documents)
            
            # Generate streaming response
            for chunk in self.generate_response_stream(
                prompt=prompt,
                context=context,
                chat_history=chat_history,
                include_sources=True
            ):
                yield chunk
                
        except Exception as e:
            logger.error(f"❌ Error in generate_with_retrieved_docs_stream: {str(e)}")
            yield f"عذراً، حدث خطأ: {str(e)}"
    
    def _build_context_from_docs(self, documents: List) -> str:
        """
        Build formatted context string from retrieved documents
        
        Args:
            documents: List of Document objects with page_content and metadata
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get('file_name', 'مصدر غير معروف')
            content = doc.page_content
            
            # Format: [Source N: filename]\ncontent
            context_parts.append(f"[المصدر {i}: {source}]\n{content}")
        
        return "\n\n".join(context_parts)
    
    def test_connection(self) -> bool:
        """
        Test connection to POE API
        
        Returns:
            True if successful, False otherwise
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "مرحبا"}
                ],
                max_tokens=10
            )
            logger.info("✅ API connection test successful")
            return True
        except Exception as e:
            logger.error(f"❌ API connection test failed: {str(e)}")
            return False
    
    def get_model_info(self) -> Dict:
        """
        Get information about current model configuration
        
        Returns:
            Dictionary with model info
        """
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "base_url": "https://api.poe.com/v1"
        }