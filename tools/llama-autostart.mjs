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
import os from 'node:os'
import path from 'node:path'
import crypto from 'node:crypto'
import { spawn, execFileSync } from 'node:child_process'
import { once } from 'node:events'
import { fileURLToPath } from 'node:url'

const scriptDir = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(scriptDir, '..')
const profilesPath = path.join(scriptDir, 'llama-profiles.json')
const logsDir = path.join(repoRoot, 'logs')
const pidFile = path.join(logsDir, 'llama-autostart.pid')

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

// Expand a leading ~ so the profile file can stay portable.
const expandHome = (p) => (p.startsWith('~') ? path.join(os.homedir(), p.slice(1)) : p)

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
  const backends = {}
  for (const [name, rel] of Object.entries(cfg.backends || {})) {
    backends[name] = path.resolve(home, rel)
  }
  const backendNames = Object.keys(backends)
  const defaultBackend =
    process.env.LLAMA_BACKEND || cfg.defaultBackend || backendNames[0] || null
  const bindHost = process.env.LLAMA_BIND_HOST || cfg.proxy?.bindHost || host
  const keyFile = path.resolve(
    expandHome(
      process.env.LLAMA_KEY_FILE || cfg.proxy?.keyFile || path.join(scriptDir, 'llama.key'),
    ),
  )
  let apiKey = null
  try {
    apiKey = fs.readFileSync(keyFile, 'utf8').trim() || null
  } catch {
    apiKey = null
  }
  const defaultModel = cfg.defaultModel || Object.keys(cfg.models || {})[0]
  const models = {}
  for (const [id, entry] of Object.entries(cfg.models || {})) {
    models[id] = {
      ...entry,
      id,
      path: path.resolve(home, entry.file),
      pinnedExe: entry.exe ? path.resolve(home, entry.exe) : null,
      exe: entry.exe ? path.resolve(home, entry.exe) : exe,
    }
  }
  return {
    cfg,
    home,
    host,
    bindHost,
    keyFile,
    apiKey,
    proxyPort,
    serverPort,
    idleMs: idleSeconds * 1000,
    startTimeoutMs: startTimeoutSeconds * 1000,
    exe,
    backends,
    backendNames,
    defaultBackend,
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

// Active runtime. The panel switches it through POST /control/backend.
let activeBackend = config.defaultBackend

// One load at a time. A second request for the same model is answered at once.
// A request for a different model is refused instead of queued.
let loadInFlight = null

function backendExe() {
  return config.backends[activeBackend] || config.exe
}

// A llama-server left behind by an earlier crash still owns the port. The proxy
// cannot adopt it, so it would wait forever for a port that never frees.
function listenPid(port) {
  try {
    const out = execFileSync('netstat', ['-ano', '-p', 'tcp'], { encoding: 'utf8' })
    for (const line of out.split(/\r?\n/)) {
      if (!line.includes('LISTENING')) continue
      if (!new RegExp(`:${port}\\s`).test(line)) continue
      const parts = line.trim().split(/\s+/)
      const pid = Number(parts[parts.length - 1])
      if (pid) return pid
    }
  } catch {
    // netstat unavailable, let the start attempt report the failure
  }
  return null
}

function imageName(pid) {
  try {
    const out = execFileSync('tasklist', ['/FI', `PID eq ${pid}`, '/FO', 'CSV', '/NH'], {
      encoding: 'utf8',
    })
    const match = out.match(/"([^"]+)"/)
    return match ? match[1].toLowerCase() : null
  } catch {
    return null
  }
}

async function clearStaleServer() {
  const pid = listenPid(config.serverPort)
  if (!pid) return
  if (child && child.pid === pid) return
  const name = imageName(pid)
  if (name && name.startsWith('llama-server')) {
    log(`stale llama-server pid ${pid} owns port ${config.serverPort}, stopping it`)
    try {
      execFileSync('taskkill', ['/PID', String(pid), '/F'], { stdio: 'ignore' })
    } catch {
      // already gone
    }
    await sleep(1500)
    return
  }
  throw new HttpError(500, `port ${config.serverPort} is used by ${name || 'another program'}`)
}

function checkPaths() {
  let ok = true
  const say = (label, value, exists) => {
    console.log(`${exists ? 'ok  ' : 'FAIL'} ${label}: ${value}`)
    if (!exists) ok = false
  }
  say('llama-server', config.exe, fs.existsSync(config.exe))
  for (const [name, exe] of Object.entries(config.backends)) {
    say(`backend ${name}`, exe, fs.existsSync(exe))
  }
  for (const model of Object.values(config.models)) {
    say(`model ${model.id}`, model.path, fs.existsSync(model.path))
    if (model.pinnedExe) {
      say(`  pinned runtime ${model.id}`, model.pinnedExe, fs.existsSync(model.pinnedExe))
    }
  }
  return ok
}

if (process.argv.includes('--check')) {
  console.log(`home: ${config.home}`)
  console.log(`proxy: ${config.bindHost}:${config.proxyPort} (openai target ${config.host}:${config.proxyPort})`)
  console.log(`server: ${config.host}:${config.serverPort}`)
  console.log(`key: ${config.apiKey ? `loaded from ${config.keyFile}` : 'MISSING, remote calls will be refused'}`)
  console.log(`idle: ${config.idleMs / 1000}s`)
  const ok = checkPaths()
  process.exit(ok ? 0 : 1)
}

fs.mkdirSync(logsDir, { recursive: true })

function ensureApiKey() {
  if (config.apiKey) return
  try {
    fs.mkdirSync(path.dirname(config.keyFile), { recursive: true })
    const generated = crypto.randomBytes(32).toString('base64url')
    fs.writeFileSync(config.keyFile, `${generated}\n`, { encoding: 'utf8', mode: 0o600 })
    config.apiKey = generated
    log(`generated API key at ${config.keyFile}`)
  } catch (error) {
    log(`cannot create API key: ${error.message}`)
  }
}

ensureApiKey()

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
const startedAt = Date.now()
let loadedAt = null
const lastThroughput = { prefill: 0, decode: 0, at: 0 }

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

function gpuSample() {
  return new Promise((resolve) => {
    let done = false
    const finish = (value) => {
      if (!done) {
        done = true
        resolve(value)
      }
    }
    try {
      const proc = spawn(
        'nvidia-smi',
        ['--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits'],
        { windowsHide: true },
      )
      let out = ''
      proc.stdout.on('data', (chunk) => {
        out += chunk.toString()
      })
      proc.on('error', () => finish(null))
      proc.on('close', () => {
        const first = (out.split(/\r?\n/)[0] || '').split(',')
        const nums = first.map((part) => Number.parseFloat(part.trim()))
        if (nums.length < 4 || nums.some((n) => !Number.isFinite(n))) {
          finish(null)
          return
        }
        finish({ usedMiB: nums[0], totalMiB: nums[1], utilPct: nums[2], tempC: nums[3] })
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

// ---------------------------------------------------------------------------
// llama-server metrics
// ---------------------------------------------------------------------------

async function fetchMetrics() {
  if (!child || state !== 'ready') return null
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 2000)
  try {
    const response = await fetch(`http://${config.host}:${config.serverPort}/metrics`, {
      signal: controller.signal,
    })
    if (!response.ok) return null
    const text = await response.text()
    const values = {}
    for (const line of text.split(/\r?\n/)) {
      if (!line || line.startsWith('#')) continue
      const space = line.lastIndexOf(' ')
      if (space < 0) continue
      const value = Number(line.slice(space + 1))
      if (Number.isFinite(value)) values[line.slice(0, space).trim()] = value
    }
    return values
  } catch {
    return null
  } finally {
    clearTimeout(timer)
  }
}

function deriveMetrics(raw, model) {
  if (!raw) return null
  const prompt = raw['llamacpp:prompt_tokens_total'] ?? 0
  const cached = raw['llamacpp:prompt_tokens_cached_total'] ?? 0
  const drafted = raw['llamacpp:spec_decode_num_draft_tokens_total'] ?? 0
  const accepted = raw['llamacpp:spec_decode_num_accepted_tokens_total'] ?? 0
  const promptBase = prompt + cached
  const maxSequence = raw['llamacpp:n_tokens_max'] ?? 0
  const window = model?.context ?? null
  const prefillTps = raw['llamacpp:prompt_tokens_seconds'] ?? 0
  const decodeTps = raw['llamacpp:predicted_tokens_seconds'] ?? 0
  if (prefillTps > 0) {
    lastThroughput.prefill = prefillTps
    lastThroughput.at = Date.now()
  }
  if (decodeTps > 0) {
    lastThroughput.decode = decodeTps
    lastThroughput.at = Date.now()
  }
  return {
    prefillTps,
    decodeTps,
    prefillTpsLast: lastThroughput.prefill,
    decodeTpsLast: lastThroughput.decode,
    throughputAgeSeconds: lastThroughput.at ? Math.round((Date.now() - lastThroughput.at) / 1000) : null,
    promptTokens: prompt,
    cachedTokens: cached,
    generatedTokens: raw['llamacpp:tokens_predicted_total'] ?? 0,
    maxSequence,
    cacheHitPct: promptBase > 0 ? (100 * cached) / promptBase : null,
    mtpDrafted: drafted,
    mtpAccepted: accepted,
    mtpAcceptPct: drafted > 0 ? (100 * accepted) / drafted : null,
    contextWindow: window,
    contextUsedPct: window && maxSequence > 0 ? (100 * maxSequence) / window : null,
    requestsProcessing: raw['llamacpp:requests_processing'] ?? 0,
  }
}

// ---------------------------------------------------------------------------
// Access control
// ---------------------------------------------------------------------------

function isLoopback(req) {
  const address = req.socket?.remoteAddress || ''
  return address === '127.0.0.1' || address === '::1' || address === '::ffff:127.0.0.1'
}

function safeEqual(a, b) {
  const left = Buffer.from(String(a))
  const right = Buffer.from(String(b))
  if (left.length !== right.length) return false
  return crypto.timingSafeEqual(left, right)
}

function requireKey(req) {
  if (!config.apiKey) throw new HttpError(503, 'proxy has no API key configured')
  const header = req.headers.authorization || ''
  const match = /^Bearer\s+(.+)$/i.exec(header)
  const provided = match ? match[1].trim() : ''
  if (!provided || !safeEqual(provided, config.apiKey)) {
    throw new HttpError(401, 'missing or invalid API key')
  }
}

function scoreAddress(address) {
  if (address.startsWith('169.254.')) return -1
  if (address.startsWith('192.168.56.')) return -1
  if (address.startsWith('192.168.')) return 3
  if (address.startsWith('10.')) return 2
  if (/^172\.(1[6-9]|2\d|3[01])\./.test(address)) return 1
  return 0
}

const lanAddresses = (() => {
  const found = []
  for (const entries of Object.values(os.networkInterfaces())) {
    for (const entry of entries || []) {
      if (entry.family !== 'IPv4' || entry.internal) continue
      if (scoreAddress(entry.address) < 0) continue
      if (!found.includes(entry.address)) found.push(entry.address)
    }
  }
  found.sort((a, b) => scoreAddress(b) - scoreAddress(a))
  return found.length > 0 ? found : ['127.0.0.1']
})()

function lanAddress() {
  return lanAddresses[0]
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
  const exe = model.pinnedExe || backendExe()
  if (!fs.existsSync(exe)) throw new HttpError(500, `llama-server missing: ${exe}`)

  await clearStaleServer()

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
  log(`starting ${id}: ${exe} ${args.join(' ')}`)

  child = spawn(exe, args, {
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
      loadedAt = Date.now()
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
  loadedAt = null
  state = 'idle'
  await waitForVramRelease()
  writePidFile()
}

async function waitForNoActiveRequests(timeoutMs = 10 * 60 * 1000) {
  const deadline = Date.now() + timeoutMs
  while (activeRequests > 0 && Date.now() < deadline) {
    await sleep(250)
  }
  if (activeRequests > 0) throw new HttpError(409, 'another request is still running')
}

function ensureModel(id, force = false, waitMs = 10 * 60 * 1000) {
  const run = swapChain.then(async () => {
    if (currentId === id && child && child.exitCode === null) return
    if (!force) await waitForNoActiveRequests(waitMs)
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
  if (!raw) return currentId || config.defaultModel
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
  const remote = !isLoopback(req)

  if (pathname.startsWith('/control/')) {
    if (remote) throw new HttpError(403, 'control routes are available on this machine only')

    if (req.method === 'GET' && pathname === '/control/state') {
      const model = currentId ? config.models[currentId] : null
      const [gpu, rawMetrics] = await Promise.all([gpuSample(), fetchMetrics()])
      sendJson(res, 200, {
        state,
        model: currentId,
        modelName: model?.name ?? null,
        context: model?.context ?? null,
        backend: activeBackend,
        backends: config.backendNames,
        loadingModel: loadInFlight,
        childPid: child ? child.pid : null,
        uptimeSeconds: Math.round((Date.now() - startedAt) / 1000),
        modelUptimeSeconds: loadedAt ? Math.round((Date.now() - loadedAt) / 1000) : 0,
        activeRequests,
        idleSeconds: Math.round(config.idleMs / 1000),
        idleLeftSeconds: child
          ? Math.max(0, Math.round((config.idleMs - (Date.now() - lastActivity)) / 1000))
          : null,
        gpu,
        metrics: deriveMetrics(rawMetrics, model),
        apiKeyPresent: Boolean(config.apiKey),
        lanUrl: `http://${lanAddress()}:${config.proxyPort}/v1`,
        lanUrls: lanAddresses.map((address) => `http://${address}:${config.proxyPort}/v1`),
        profiles: Object.values(config.models).map((entry) => ({
          id: entry.id,
          name: entry.name ?? entry.id,
          context: entry.context ?? null,
          vramMiB: entry.vramMiB ?? null,
          present: fs.existsSync(entry.path),
        })),
      })
      return
    }

    if (req.method === 'POST' && pathname === '/control/load') {
      const raw = await readBody(req)
      let requested = config.defaultModel
      if (raw.length > 0) {
        const parsed = JSON.parse(raw.toString('utf8'))
        requested = parsed.model ?? requested
      }
      const id = resolveModelId(requested)
      if (!id) throw new HttpError(400, `unknown model '${requested}'`)
      const force = url.searchParams.get('force') === '1'
      if (loadInFlight) {
        if (loadInFlight === id) {
          sendJson(res, 200, { ok: true, model: id, already: true })
          return
        }
        throw new HttpError(409, `busy: ${loadInFlight} is still loading`)
      }
      loadInFlight = id
      try {
        await ensureModel(id, force, 15000)
      } finally {
        loadInFlight = null
      }
      sendJson(res, 200, { ok: true, model: id })
      return
    }

    if (req.method === 'POST' && pathname === '/control/backend') {
      const raw = await readBody(req)
      let requested = null
      try {
        requested = JSON.parse(raw.toString('utf8')).backend ?? null
      } catch {
        throw new HttpError(400, 'body must be JSON with a backend field')
      }
      if (!requested || !config.backends[requested]) {
        throw new HttpError(400, `unknown backend '${requested}', known: ${config.backendNames.join(', ')}`)
      }
      activeBackend = requested
      log(`backend set to ${activeBackend} (${config.backends[activeBackend]})`)
      sendJson(res, 200, {
        ok: true,
        backend: activeBackend,
        reloadRequired: Boolean(child),
      })
      return
    }

    if (req.method === 'POST' && pathname === '/control/unload') {
      const force = url.searchParams.get('force') === '1'
      if (loadInFlight) throw new HttpError(409, `busy: ${loadInFlight} is still loading`)
      if (activeRequests > 0 && !force) {
        throw new HttpError(409, `${activeRequests} request(s) in flight, pass force=1 to stop anyway`)
      }
      await stopChild('control unload')
      sendJson(res, 200, { ok: true })
      return
    }

    if (req.method === 'GET' && pathname === '/control/log') {
      const lines = Number(url.searchParams.get('lines')) || 200
      const logPath = currentId ? path.join(logsDir, `llama-server-${currentId}.log`) : null
      sendJson(res, 200, {
        model: currentId,
        text: logPath ? tail(logPath, Math.min(lines, 2000)) : '',
      })
      return
    }

    if (req.method === 'GET' && pathname === '/control/gpu') {
      sendJson(res, 200, { gpu: await gpuSample() })
      return
    }

    if (req.method === 'GET' && pathname === '/control/key') {
      sendJson(res, 200, { key: config.apiKey, file: config.keyFile })
      return
    }

    throw new HttpError(404, `unknown control route '${pathname}'`)
  }

  if (req.method === 'GET' && (pathname === '/health' || pathname === '/v1/health')) {
    if (remote) throw new HttpError(403, 'health is available on this machine only')
    sendJson(res, 200, {
      status: 'ok',
      proxy: true,
      proxyPid: process.pid,
      state,
      model: currentId,
      backend: activeBackend,
      childPid: child ? child.pid : null,
      activeRequests,
      idleSeconds: config.idleMs / 1000,
    })
    return
  }

  if (req.method === 'GET' && (pathname === '/v1/models' || pathname === '/models')) {
    if (remote) requireKey(req)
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
    if (remote) throw new HttpError(403, 'shutdown is available on this machine only')
    sendJson(res, 202, { status: 'stopping' })
    setTimeout(() => {
      void shutdown(0)
    }, 50)
    return
  }

  const body = ['GET', 'HEAD'].includes(req.method) ? Buffer.alloc(0) : await readBody(req)
  if (remote) requireKey(req)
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

server.listen(config.proxyPort, config.bindHost, async () => {
  await clearOrphan()
  writePidFile()
  log(`proxy listening on http://${config.bindHost}:${config.proxyPort}`)
  log(`openai endpoint for other devices: http://${lanAddress()}:${config.proxyPort}/v1`)
  log(`remote auth: ${config.apiKey ? `bearer key from ${config.keyFile}` : 'DISABLED, no key file'}`)
  log(`llama-server target: ${config.exe} on ${config.host}:${config.serverPort}`)
  log(`idle stop: ${config.idleMs / 1000}s`)

  // A program already bound to 127.0.0.1:port wins over this wildcard bind on
  // Windows, so every loopback caller would reach that program instead. Verify
  // that loopback answers with our own pid.
  try {
    const probe = await fetch(`http://${config.host}:${config.proxyPort}/health`, {
      signal: AbortSignal.timeout(3000),
    })
    const body = await probe.json().catch(() => null)
    if (!body || body.proxyPid !== process.pid) {
      log(`FATAL: ${config.host}:${config.proxyPort} is answered by another program`)
      log(`FATAL: its proxyPid is ${body?.proxyPid ?? 'unknown'}, this process is ${process.pid}`)
      log('FATAL: stop that program, then start the proxy again')
      process.exit(1)
    }
    log('loopback check: this process answers on 127.0.0.1')
  } catch (error) {
    log(`loopback check failed: ${error.message}`)
  }

  setInterval(() => {
    if (shuttingDown || activeRequests > 0 || !child) return
    if (state === 'loading' || state === 'stopping') return
    if (Date.now() - lastActivity >= config.idleMs) {
      void stopChild('idle timeout').catch((error) => log(`idle stop failed: ${error.message}`))
    }
  }, 5000)
})
