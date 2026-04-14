const chatForm = document.getElementById('chat-form');
const userInput = document.getElementById('user-input');
const chatBox = document.getElementById('chat-box');
const statusDiv = document.getElementById('status');

chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const message = userInput.value.trim();
    if (!message) return;

    // 1. Display User Message
    appendMessage('user', message);
    userInput.value = '';
    userInput.disabled = true;
    statusDiv.textContent = "Thinking...";

    // 2. Create placeholder for Assistant Message
    const assistantMsgDiv = document.createElement('div');
    assistantMsgDiv.classList.add('message', 'assistant');
    chatBox.appendChild(assistantMsgDiv);
    
    try {
        // 3. Send Request to Backend
        const response = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: message })
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            const chunk = decoder.decode(value);
            // The backend sends JSON objects, e.g., {"content": "Hello"}
            // We split by } to handle multiple objects in one chunk (basic parsing)
            const parts = chunk.split('}');
            
            parts.forEach((part, index) => {
                if (part.trim() === '') return;
                // Re-add closing brace lost in split for valid JSON, excluding the very last empty split
                const jsonStr = part + (index < parts.length - 1 || part.endsWith('}') ? '' : '}');
                
                try {
                    const parsed = JSON.parse(jsonStr);
                    if (parsed.content) {
                        assistantMsgDiv.textContent += parsed.content;
                        // Auto scroll to bottom
                        chatBox.scrollTop = chatBox.scrollHeight;
                    }
                    if (parsed.error) {
                        assistantMsgDiv.textContent += " [ERROR: " + parsed.error + "]";
                        assistantMsgDiv.style.color = "red";
                    }
                } catch (err) {
                    console.warn("Skipping partial chunk", err);
                }
            });
        }
        statusDiv.textContent = "System Ready";

    } catch (err) {
        assistantMsgDiv.textContent = "Error: Could not connect to backend.";
        statusDiv.textContent = "Error";
    } finally {
        userInput.disabled = false;
        userInput.focus();
    }
});

function appendMessage(role, text) {
    const div = document.createElement('div');
    div.classList.add('message', role);
    div.textContent = text;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
}
