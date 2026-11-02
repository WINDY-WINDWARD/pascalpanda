#!/usr/bin/env node
// Local llama.cpp supervisor for OpenCode.
//
// Listens on the proxy port, starts llama-server on demand, swaps models when a
// different one is requested, and stops the server after an idle period.
//
// Usage:
//   node tools/llama-autostart.mjs            start the proxy
//   node tools/llama-autostart.mjs --check    validate config and paths, then exit

import http from 'node:http'
import fs from 'node:fs'
import path from 'node:path'
import { spawn, execFileSync } from 'node:child_process'
import { once } from 'node:events'
import { fileURLToPath } from 'node:url'

const scriptDir = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(scriptDir, '..')
const profilesPath = path.join(scriptDir, 'llama-profiles.json')
const logsDir = path.join(repoRoot, 'logs')
const pidFile = path.join(logsDir, 'llama-autostart.pid')

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function log(message) {
  const stamp = new Date().toISOString()
  console.log(`${stamp} ${message}`)
}

class HttpError extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

function loadConfig() {
  const raw = fs.readFileSync(profilesPath, 'utf8')
  const cfg = JSON.parse(raw)
  const home = path.resolve(process.env.LLAMA_HOME || cfg.home || repoRoot)
  const host = cfg.proxy?.host || '127.0.0.1'
  const proxyPort = Number(process.env.LLAMA_PROXY_PORT || cfg.proxy?.port || 8090)
  const serverPort = Number(process.env.LLAMA_SERVER_PORT || cfg.server?.port || 8081)
  const idleSeconds = Number(process.env.LLAMA_IDLE_SECONDS || cfg.proxy?.idleSeconds || 900)
  const startTimeoutSeconds = Number(
    process.env.LLAMA_START_TIMEOUT_SECONDS || cfg.proxy?.startTimeoutSeconds || 240,
  )
  const exe = path.resolve(home, cfg.server.exe)
  const defaultModel = cfg.defaultModel || Object.keys(cfg.models || {})[0]
  const models = {}
  for (const [id, entry] of Object.entries(cfg.models || {})) {
    models[id] = {
      ...entry,
      id,
      path: path.resolve(home, entry.file),
    }
  }
  return {
    cfg,
    home,
    host,
    proxyPort,
    serverPort,
    idleMs: idleSeconds * 1000,
    startTimeoutMs: startTimeoutSeconds * 1000,
    exe,
    models,
    defaultModel,
    commonArgs: cfg.proxy?.commonArgs || [],
  }
}

let config
try {
  config = loadConfig()
} catch (error) {
  console.error(`cannot read profiles: ${error.message}`)
  process.exit(1)
}

function checkPaths() {
  let ok = true
  const say = (label, value, exists) => {
    console.log(`${exists ? 'ok  ' : 'FAIL'} ${label}: ${value}`)
    if (!exists) ok = false
  }
  say('llama-server', config.exe, fs.existsSync(config.exe))
  for (const model of Object.values(config.models)) {
    say(`model ${model.id}`, model.path, fs.existsSync(model.path))
  }
  return ok
}

if (process.argv.includes('--check')) {
  console.log(`home: ${config.home}`)
  console.log(`proxy: ${config.host}:${config.proxyPort}`)
  console.log(`server: ${config.host}:${config.serverPort}`)
  console.log(`idle: ${config.idleMs / 1000}s`)
  const ok = checkPaths()
  process.exit(ok ? 0 : 1)
}

fs.mkdirSync(logsDir, { recursive: true })

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

let child = null
let currentId = null
let state = 'idle' // idle | loading | ready | stopping
let activeRequests = 0
let lastActivity = Date.now()
let shuttingDown = false
let swapChain = Promise.resolve()

function writePidFile() {
  const payload = {
    proxyPid: process.pid,
    childPid: child ? child.pid : null,
    model: currentId,
    updatedAt: new Date().toISOString(),
  }
  try {
    fs.writeFileSync(pidFile, JSON.stringify(payload, null, 2), 'utf8')
  } catch (error) {
    log(`cannot write pidfile: ${error.message}`)
  }
}

function processAlive(pid) {
  if (!pid) return false
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

async function clearOrphan() {
  let previous = null
  try {
    previous = JSON.parse(fs.readFileSync(pidFile, 'utf8'))
  } catch {
    return
  }
  const pid = previous?.childPid
  if (pid && processAlive(pid)) {
    log(`stopping orphan llama-server pid ${pid}`)
    try {
      execFileSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore' })
    } catch {
      // already gone
    }
    await sleep(1500)
  }
}

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

function gpuUsedMiB() {
  return new Promise((resolve) => {
    let done = false
    const finish = (value) => {
      if (!done) {
        done = true
        resolve(value)
      }
    }
    try {
      const proc = spawn('nvidia-smi', ['--query-gpu=memory.used', '--format=csv,noheader,nounits'], {
        windowsHide: true,
      })
      let out = ''
      proc.stdout.on('data', (chunk) => {
        out += chunk.toString()
      })
      proc.on('error', () => finish(null))
      proc.on('close', () => {
        const value = Number.parseInt(out.split(/\r?\n/)[0]?.trim() || '', 10)
        finish(Number.isFinite(value) ? value : null)
      })
      setTimeout(() => {
        try {
          proc.kill()
        } catch {
          // ignore
        }
        finish(null)
      }, 4000)
    } catch {
      finish(null)
    }
  })
}

async function waitForVramRelease(timeoutMs = 60000) {
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    const used = await gpuUsedMiB()
    if (used === null || used < 2000) return
    await sleep(1000)
  }
  log('warning: VRAM did not drop before the timeout, continuing')
}

// ---------------------------------------------------------------------------
// llama-server lifecycle
// ---------------------------------------------------------------------------

function serverArgs(model) {
  const common = []
  for (let i = 0; i < config.commonArgs.length; i += 1) {
    const arg = config.commonArgs[i]
    if (arg === '-c' || arg === '--ctx-size' || arg === '-ngl' || arg === '--n-gpu-layers') {
      i += 1
      continue
    }
    common.push(arg)
  }
  return [
    '-m',
    model.path,
    '-c',
    String(model.context || 131072),
    ...common,
    '--host',
    config.host,
    '--port',
    String(config.serverPort),
    ...(model.args || []),
  ]
}

async function healthOk(timeoutMs = 1500) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(`http://${config.host}:${config.serverPort}/health`, {
      signal: controller.signal,
    })
    return response.ok
  } catch {
    return false
  } finally {
    clearTimeout(timer)
  }
}

function tail(file, lines = 25) {
  try {
    const text = fs.readFileSync(file, 'utf8')
    return text.split(/\r?\n/).slice(-lines).join('\n')
  } catch {
    return '(no log)'
  }
}

async function startModel(id) {
  const model = config.models[id]
  if (!model) throw new HttpError(400, `unknown model '${id}'`)
  if (!fs.existsSync(model.path)) throw new HttpError(500, `model file missing: ${model.path}`)
  if (!fs.existsSync(config.exe)) throw new HttpError(500, `llama-server missing: ${config.exe}`)

  state = 'loading'
  lastActivity = Date.now()
  const logPath = path.join(logsDir, `llama-server-${id}.log`)
  try {
    if (fs.statSync(logPath).size > 32 * 1024 * 1024) fs.truncateSync(logPath, 0)
  } catch {
    // file does not exist yet
  }

  const out = fs.createWriteStream(logPath, { flags: 'a' })
  const args = serverArgs(model)
  log(`starting ${id}: ${config.exe} ${args.join(' ')}`)

  child = spawn(config.exe, args, {
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      GGML_CUDA_GRAPH_OPT: '1',
      CUDA_MODULE_LOADING: 'LAZY',
    },
  })
  child.stdout.pipe(out)
  child.stderr.pipe(out)

  const spawned = child
  spawned.on('exit', (code, signal) => {
    log(`llama-server ${id} exited code=${code} signal=${signal}`)
    if (child === spawned) {
      child = null
      currentId = null
      if (state !== 'stopping' && state !== 'idle') state = 'idle'
      writePidFile()
    }
  })

  const deadline = Date.now() + config.startTimeoutMs
  while (Date.now() < deadline) {
    if (spawned.exitCode !== null) {
      throw new HttpError(500, `llama-server exited during startup:\n${tail(logPath)}`)
    }
    if (await healthOk()) {
      currentId = id
      state = 'ready'
      lastActivity = Date.now()
      writePidFile()
      log(`model ready: ${id}`)
      return
    }
    await sleep(500)
  }

  await stopChild('startup timeout')
  throw new HttpError(504, `llama-server did not become healthy within ${config.startTimeoutMs / 1000}s`)
}

async function stopChild(reason) {
  const running = child
  if (!running) {
    currentId = null
    state = 'idle'
    writePidFile()
    return
  }
  state = 'stopping'
  log(`stopping llama-server pid ${running.pid} (${reason})`)
  try {
    running.kill()
  } catch {
    // ignore
  }
  const exited = await Promise.race([
    once(running, 'exit').then(() => true).catch(() => true),
    sleep(15000).then(() => false),
  ])
  if (!exited || running.exitCode === null) {
    try {
      execFileSync('taskkill', ['/PID', String(running.pid), '/T', '/F'], { stdio: 'ignore' })
    } catch {
      // already gone
    }
    await sleep(1000)
  }
  if (child === running) child = null
  currentId = null
  state = 'idle'
  await waitForVramRelease()
  writePidFile()
}

async function waitForNoActiveRequests(timeoutMs = 10 * 60 * 1000) {
  const deadline = Date.now() + timeoutMs
  while (activeRequests > 0 && Date.now() < deadline) {
    await sleep(250)
  }
  if (activeRequests > 0) throw new HttpError(503, 'timed out waiting for the active request to finish')
}

function ensureModel(id) {
  const run = swapChain.then(async () => {
    if (currentId === id && child && child.exitCode === null) return
    await waitForNoActiveRequests()
    if (currentId !== null) await stopChild('model swap')
    await startModel(id)
  })
  swapChain = run.catch(() => {})
  return run
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

function readBody(req, limit = 256 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = []
    let size = 0
    req.on('data', (chunk) => {
      size += chunk.length
      if (size > limit) {
        reject(new HttpError(413, 'request body too large'))
        req.destroy()
        return
      }
      chunks.push(chunk)
    })
    req.on('end', () => resolve(Buffer.concat(chunks)))
    req.on('error', reject)
  })
}

function resolveModelId(raw) {
  if (!raw) return config.defaultModel
  const id = String(raw).replace(/^local\//, '')
  return config.models[id] ? id : null
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload)
  res.writeHead(status, {
    'content-type': 'application/json',
    'content-length': Buffer.byteLength(body),
  })
  res.end(body)
}

function proxyRequest(req, res, body, targetModel) {
  activeRequests += 1
  let finished = false
  const finish = () => {
    if (finished) return
    finished = true
    activeRequests = Math.max(0, activeRequests - 1)
    lastActivity = Date.now()
  }
  res.on('finish', finish)
  res.on('close', finish)

  const headers = { ...req.headers }
  headers.host = `${config.host}:${config.serverPort}`

  const upstream = http.request(
    {
      host: config.host,
      port: config.serverPort,
      path: req.url,
      method: req.method,
      headers,
      agent: false,
    },
    (upstreamRes) => {
      res.writeHead(upstreamRes.statusCode || 502, upstreamRes.headers)
      upstreamRes.pipe(res)
    },
  )

  upstream.setTimeout(0)
  upstream.on('error', (error) => {
    finish()
    if (!res.headersSent) {
      sendJson(res, 502, { error: { message: `llama-server proxy error: ${error.message}` } })
    } else {
      res.end()
    }
  })

  if (body && body.length > 0) upstream.end(body)
  else upstream.end()

  res.on('close', () => {
    if (!res.writableEnded) upstream.destroy()
  })
}

async function route(req, res) {
  const url = new URL(req.url, `http://${config.host}:${config.proxyPort}`)
  const pathname = url.pathname

  if (req.method === 'GET' && (pathname === '/health' || pathname === '/v1/health')) {
    sendJson(res, 200, {
      status: 'ok',
      proxy: true,
      proxyPid: process.pid,
      state,
      model: currentId,
      childPid: child ? child.pid : null,
      activeRequests,
      idleSeconds: config.idleMs / 1000,
    })
    return
  }

  if (req.method === 'GET' && (pathname === '/v1/models' || pathname === '/models')) {
    const data = Object.values(config.models).map((model) => ({
      id: model.id,
      object: 'model',
      created: 0,
      owned_by: 'local',
    }))
    sendJson(res, 200, { object: 'list', data })
    return
  }

  if (req.method === 'POST' && pathname === '/shutdown') {
    sendJson(res, 202, { status: 'stopping' })
    setTimeout(() => {
      void shutdown(0)
    }, 50)
    return
  }

  const body = ['GET', 'HEAD'].includes(req.method) ? Buffer.alloc(0) : await readBody(req)
  let requested = null
  if (body.length > 0) {
    try {
      const parsed = JSON.parse(body.toString('utf8'))
      requested = parsed.model ?? null
    } catch {
      throw new HttpError(400, 'request body is not valid JSON')
    }
  }

  const modelId = resolveModelId(requested)
  if (!modelId) {
    throw new HttpError(400, `unknown model '${requested}'. known: ${Object.keys(config.models).join(', ')}`)
  }

  await ensureModel(modelId)
  proxyRequest(req, res, body, modelId)
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

const server = http.createServer((req, res) => {
  route(req, res).catch((error) => {
    const status = error instanceof HttpError ? error.status : 500
    log(`request failed ${req.method} ${req.url}: ${error.message}`)
    if (!res.headersSent) {
      sendJson(res, status, { error: { message: error.message } })
    } else {
      res.end()
    }
  })
})

server.requestTimeout = 0
server.headersTimeout = 60000
server.timeout = 0
server.keepAliveTimeout = 65000

async function shutdown(code) {
  if (shuttingDown) return
  shuttingDown = true
  log('shutting down')
  try {
    await stopChild('shutdown')
  } finally {
    try {
      fs.unlinkSync(pidFile)
    } catch {
      // ignore
    }
    server.close()
    process.exit(code)
  }
}

process.on('SIGINT', () => {
  void shutdown(0)
})
process.on('SIGTERM', () => {
  void shutdown(0)
})
process.on('uncaughtException', (error) => {
  log(`uncaught exception: ${error.stack || error.message}`)
  void shutdown(1)
})
process.on('unhandledRejection', (error) => {
  log(`unhandled rejection: ${error?.stack || error}`)
})

server.on('error', (error) => {
  if (error.code === 'EADDRINUSE') {
    log(`proxy already running on ${config.host}:${config.proxyPort}`)
    process.exit(0)
  }
  log(`server error: ${error.message}`)
  process.exit(1)
})

server.listen(config.proxyPort, config.host, async () => {
  await clearOrphan()
  writePidFile()
  log(`proxy listening on http://${config.host}:${config.proxyPort}`)
  log(`llama-server target: ${config.exe} on ${config.host}:${config.serverPort}`)
  log(`idle stop: ${config.idleMs / 1000}s`)

  setInterval(() => {
    if (shuttingDown || activeRequests > 0 || !child) return
    if (state === 'loading' || state === 'stopping') return
    if (Date.now() - lastActivity >= config.idleMs) {
      void stopChild('idle timeout').catch((error) => log(`idle stop failed: ${error.message}`))
    }
  }, 5000)
})
