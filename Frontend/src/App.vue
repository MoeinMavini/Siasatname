
<script setup>
import { ref, reactive } from 'vue'
import {
  ElABubble,
  ElABubbleList,
  ElASender
} from 'element-ai-vue'

const messages = ref([
  {
    role: 'assistant',
    content: 'Hello! How can I help you today?'
  }
])

const input = ref('')
const loading = ref(false)
const threadId = crypto.randomUUID()


async function sendMessage(content) {
  const message = new DOMParser()
    .parseFromString(content, 'text/html')
    .body.textContent.trim()

  if (!message || loading.value) return

  messages.value.push({
    role: 'user',
    content: message
  })

  input.value = ''
  loading.value = true

  // Create an empty assistant message to fill progressively.
 const assistantMessage = reactive({
  role: 'assistant',
  content: ''
})

messages.value.push(assistantMessage)

  try {
    const response = await fetch(
      //'http://127.0.0.1:8000/api/chat/stream',
      'https://fastapi-free.chbkn.dev/api/chat/stream',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          message: message,
          thread_id: threadId
        })
      }
    )

    if (!response.ok) {
      throw new Error(`HTTP error: ${response.status}`)
    }

    if (!response.body) {
      throw new Error('Streaming is not supported by this response.')
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()

    let buffer = ''
    let finished = false

    while (!finished) {
      const { value, done } = await reader.read()

      if (done) break

      buffer += decoder.decode(value, { stream: true })

      const events = buffer.split(/\r?\n\r?\n/)
      buffer = events.pop() ?? ''

      for (const event of events) {
        const line = event
          .split(/\r?\n/)
          .find(line => line.startsWith('data:'))

        if (!line) continue

        const data = line.slice(5).trimStart()

        if (data === '[DONE]') {
          finished = true
          break
        }

        const payload = JSON.parse(data)

        if (payload.error) {
          throw new Error(payload.error)
        }

        assistantMessage.content += payload.token
      }
    }

  } catch (error) {
    console.error('Chat request failed:', error)

    assistantMessage.content =
      'Sorry, something went wrong while contacting the server.'

  } finally {
    loading.value = false
  }
}


</script>

<template>
  <main class="chat">
    <h1>My AI Assistant</h1>

    <ElABubbleList class="messages">
      <ElABubble
        v-for="(message, index) in messages"
        :key="index"
        :content="message.content"
        :placement="message.role === 'user' ? 'end' : 'start'"
        :is-markdown="message.role === 'assistant'"
      />
    </ElABubbleList>

    <ElASender
      v-model="input"
      v-model:loading="loading"
      placeholder="Ask me anything..."
      @send="sendMessage"
    />
  </main>
</template>

<style scoped>
.chat {
  max-width: 850px;
  height: 90vh;
  margin: 20px auto;
  padding: 20px;
  display: flex;
  flex-direction: column;
}

.messages {
  flex: 1;
  min-height: 0;
}
</style>
