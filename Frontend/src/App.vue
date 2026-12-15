<script setup>
import { ref, reactive, watch, nextTick } from 'vue'
import {
  ElABubble,
  ElABubbleList,
  ElASender
} from 'element-ai-vue'

const messages = ref([
  {
    role: 'assistant',
    content: "Welcome! Unravel the doctrine of the Seljuk kingdom through Nizam al-Mulk's Siyāsat-nāma."
  }
])

const input = ref('')
const loading = ref(false)
const threadId = crypto.randomUUID()
const mode = ref('default')// Assistant Mode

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
      'https://siasatname.onrender.com/api/chat/stream',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          message: message,
          thread_id: threadId,
          mode: mode.value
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

//After assistant answers scrolls to the buttom
watch(loading, async (isLoading, wasLoading) => {
  if (wasLoading && !isLoading) {
    await nextTick()
    window.scrollTo({
      top: document.documentElement.scrollHeight,
      behavior: 'smooth'
    })
  }
})

</script>

<template>
  <main class="assistant">
    <div class="chat">
      <h1>Assistant on The Book of Government</h1>

      <div class="chat-layout">

        <!-- Left sidebar -->
        <aside class="mode-selector">
          <h2>Tone and Rigor</h2>

          <label>
            <input type="radio" v-model="mode" value="strict">
            Strict
          </label>

          <label>
            <input type="radio" v-model="mode" value="default">
            Default
          </label>

          <label>
            <input type="radio" v-model="mode" value="casual">
            Casual
          </label>
        </aside>

        <!-- Chat area -->
        <section class="conversation">
          <ElABubbleList class="messages">
            <ElABubble
              v-for="(message, index) in messages"
              :key="index"
              :content="message.content || (loading && message.role === 'assistant' ? '...' : '')"
              :placement="message.role === 'user' ? 'end' : 'start'"
              :is-markdown="message.role === 'assistant'"
            />
          </ElABubbleList>

          <ElASender
            v-model="input"
            v-model:loading="loading"
            placeholder="Ask a Question"
            @send="sendMessage"
          />
        </section>

      </div>
    </div>
  </main>
</template>

<style scoped>

.assistant{
  background-color: var(--vt-c-white);
}

.chat {
  width: min(85%, 1250px);
  margin: 0 auto;
  padding-top: 20px;
  padding-bottom: 50px;
  box-sizing: border-box;
}

.chat h1{
  text-align: center;
  padding-bottom: 30px;
}

.chat-layout {
  display: grid;
  grid-template-columns: 180px minmax(0, 1fr);
  gap: 24px;
  min-height: 75vh;
}

.mode-selector {
  display: flex;
  align-self: flex-start;
  width: fit-content;
  flex-direction: column;
  align-items: flex-start;
  gap: 12px;
  padding: 20px;
  border-right: 1px solid var(--seljuk-heretige);
}

.mode-selector h2 {
  font-size: 16px;
  margin: 0;
  font-weight: bold;
}

.mode-selector label {
  display: flex;
  align-items: center;
  gap: 10px;
  cursor: pointer;
}

.conversation {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.messages {
  flex: 1;
  min-height: 400px;
  overflow-y: auto;
}

.el-ai-sender{
  position: fixed;
  bottom: 20px;
  left: 50%;
  transform: translateX(-50%);
  width: min(65%, 1110px);
  padding: 14px;
  box-sizing: border-box;
  background-color: var(--vt-c-white);
  border-radius: 7px;
}

:deep(.el-ai-sender__send-btn) {
  background-color: var(--seljuk-heretige) !important;
  border-radius: 15%;
}

:deep(.el-ai-sender__send-btn.disabled) {
  background-color: var(--el-ai-send-btn-bg-disabled-color) !important;
  border-radius: 15%;
}

@media (max-width: 650px) {
  .chat{
    padding: 4px;
    padding-top: 15px;
  }

  .chat-layout {
    grid-template-columns: 1fr;
  }

  .chat h1{
  text-align: center;
  padding-bottom: 20px;
  }

  .conversation{
    padding-bottom: 40px;
  }

  .el-ai-sender{
  width: 90%;
  }

  .mode-selector {
    flex-direction: row;
    flex-wrap: wrap;
    padding: 0px;
    padding-top: 10px;
    padding-bottom: 10px;
    border-right: none;
    border-bottom: 1px solid var(--seljuk-heretige);
    border-top: 1px solid var(--seljuk-heretige);
  }

  .mode-selector h2 {
    width: 100%;
    font-size: 16px;
    font-weight: bold;
  }

}
</style>
