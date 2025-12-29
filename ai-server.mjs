// server/ai-server.mjs
import express from "express";
import cors from "cors";
import multer from "multer";
import OpenAI from "openai";
import { toFile } from "openai/uploads";
import dotenv from "dotenv";
dotenv.config();

const app = express();
const upload = multer();

// Helpers: asegurar extensión coherente con el mimetype (mejora compatibilidad con STT)
function inferExtension(mimetype = "", fallback = "webm") {
  const mt = (mimetype || "").toLowerCase();
  if (mt.includes("webm")) return "webm";
  if (mt.includes("wav")) return "wav";
  if (mt.includes("mpeg") || mt.includes("mp3")) return "mp3";
  if (mt.includes("mp4") || mt.includes("m4a") || mt.includes("aac")) return "m4a";
  if (mt.includes("ogg") || mt.includes("opus")) return "ogg";
  return fallback;
}

// Cliente de OpenAI usando la API key del .env
const client = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

// Middlewares básicos
app.use(cors());
app.use(express.json());

// RUTAS DE PRUEBA (GET) — para verificar que el servidor está vivo
app.get("/", (req, res) => {
  res.status(200).json({
    ok: true,
    service: "mrn-ai-server",
    message: "Server is running ✅",
  });
});

app.get("/health", (req, res) => {
  res.status(200).json({
    ok: true,
    status: "healthy",
    timestamp: new Date().toISOString(),
  });
});

// ---------- RUTA: IMAGEN -> TEXTO (OCR) ----------
app.post("/api/ai/image-to-text", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ ok: false, error: "No se recibió ninguna imagen." });
    }

    const { buffer, mimetype } = req.file;
    const base64 = buffer.toString("base64");
    const dataUrl = `data:${mimetype};base64,${base64}`;

    const completion = await client.chat.completions.create({
      model: "gpt-4o-mini",
      messages: [
        {
          role: "user",
          content: [
            {
              type: "text",
              text: "Extrae todo el texto legible que encuentres en esta imagen. Si no hay texto, responde solo con la frase: \"No se encontró texto legible.\"",
            },
            {
              type: "image_url",
              image_url: {
                url: dataUrl,
              },
            },
          ],
        },
      ],
    });

    const text = completion.choices?.[0]?.message?.content ?? "";
    res.json({ ok: true, text });
  } catch (err) {
    console.error("Error en /image-to-text:", err);
    res.status(500).json({ ok: false, error: "Error procesando la imagen." });
  }
});

// ---------- RUTA: IMAGEN -> DESCRIPCIÓN ----------
app.post(
  "/api/ai/image-to-description",
  upload.single("image"),
  async (req, res) => {
    try {
      if (!req.file) {
        return res.status(400).json({ ok: false, error: "No se recibió ninguna imagen." });
      }

      const { buffer, mimetype } = req.file;
      const base64 = buffer.toString("base64");
      const dataUrl = `data:${mimetype};base64,${base64}`;

      const completion = await client.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [
          {
            role: "user",
            content: [
              {
                type: "text",
                text: "Describe detalladamente lo que ves en esta imagen como si fuera una nota organizada. Usa oraciones completas y separa en párrafos si es necesario.",
              },
              {
                type: "image_url",
                image_url: {
                  url: dataUrl,
                },
              },
            ],
          },
        ],
      });

      const text = completion.choices?.[0]?.message?.content ?? "";
      res.json({ ok: true, text });
    } catch (err) {
      console.error("Error en /image-to-description:", err);
      res.status(500).json({ ok: false, error: "Error procesando la imagen." });
    }
  }
);


// ---------- RUTA: NOTA -> RESUMEN ----------
app.post("/api/ai/note-to-summary", async (req, res) => {
  try {
    const { text, title } = req.body || {};
    const noteText = (text || "").toString().trim();
    const noteTitle = (title || "").toString().trim();

    if (!noteText) {
      return res.status(400).json({ ok: false, error: "No se recibió texto para resumir." });
    }

    // Evitar inputs absurdamente grandes (MVP): recorta y avisa en el prompt.
    const MAX_CHARS = 12000;
    const wasTrimmed = noteText.length > MAX_CHARS;
    const safeText = wasTrimmed ? noteText.slice(0, MAX_CHARS) : noteText;

    const completion = await client.chat.completions.create({
      model: "gpt-4o-mini",
      temperature: 0.15,
      messages: [
        {
          role: "system",
          content:
            "Eres un asistente que resume TEXTO PROPORCIONADO por el usuario. Debes ahorrar tiempo de lectura y trabajo mental usando SOLO la información del texto. NO uses fuentes externas. NO inventes datos. NO hagas suposiciones.",
        },
        {
          role: "user",
          content:
            `Genera un resumen en español con el siguiente FORMATO EXACTO.\n` +
            `\n` +
            `REGLAS ANTI-ALUCINACIÓN (OBLIGATORIAS):\n` +
            `- Solo puedes afirmar cosas que estén explícitas en el texto.\n` +
            `- Si un dato/interpretación NO está claramente sustentada, escribe exactamente: "No se puede inferir".\n` +
            `- No agregues detalles nuevos (nombres, lugares, causas, intenciones o conclusiones) no mencionados.\n` +
            `\n` +
            `FORMATO (respeta saltos de línea y encabezados):\n` +
            `TL;DR: <1 a 2 frases, máximo 220 caracteres>\n` +
            `\n` +
            `CLAVES:\n` +
            `- <3 a 6 viñetas, máximo 120 caracteres cada una>\n` +
            `\n` +
            `ENFOQUE: <1 frase sobre el enfoque/tema del texto si es evidente; si no, "No se puede inferir">\n` +
            `TONO: <una palabra entre: neutro / descriptivo / técnico / narrativo / emocional ; si no es evidente, "No se puede inferir">\n` +
            `\n` +
            `Si el texto fue recortado por longitud, agrega al inicio una línea exacta:\n` +
            `"Resumen parcial (texto recortado)"\n` +
            `\n` +
            `Título: ${noteTitle || "(sin título)"}\n` +
            `\n` +
            `TEXTO A RESUMIR:\n` +
            `"""\n${safeText}\n"""`,
        },
      ],
    });

    let summary = completion.choices?.[0]?.message?.content ?? "";
    summary = (summary || "").toString().trim();

    if (!summary) {
      return res.status(500).json({ ok: false, error: "No se pudo generar el resumen." });
    }

    // Prefijo si recortamos el texto (para honestidad).
    if (wasTrimmed && !summary.toLowerCase().includes("resumen parcial")) {
      summary = "Resumen parcial (texto recortado)\n" + summary;
    }

    res.json({ ok: true, summary });
  } catch (err) {
    console.error("Error en /note-to-summary:", err);
    res.status(500).json({ ok: false, error: "Error generando el resumen." });
  }
});


// ---------- RUTA: AUDIO -> TEXTO ----------
app.post("/api/ai/audio-to-text", upload.single("audio"), async (req, res) => {
  console.log("AUDIO FILE RECIBIDO:", {
    hasFile: !!req.file,
    size: req.file?.size,
    mimetype: req.file?.mimetype,
    originalname: req.file?.originalname,
  });
  try {
    if (!req.file) {
      return res.status(400).json({ ok: false, error: "No se recibió ningún audio." });
    }

    // OpenAI SDK v6 espera un "Uploadable" real. Convertimos el buffer de multer
    // en un File compatible usando toFile().
    const ext = inferExtension(req.file.mimetype, "webm");
    const baseName = (req.file.originalname || "audio").replace(/\.[^/.]+$/, "");
    const filename = `${baseName}.${ext}`;

    const file = await toFile(
      req.file.buffer,
      filename,
      { type: req.file.mimetype || `audio/${ext}` }
    );

    const transcription = await client.audio.transcriptions.create({
      file,
      model: "gpt-4o-transcribe",
      language: "es"
    });

    res.json({ ok: true, text: transcription.text });
  } catch (err) {
    console.error("Error en /audio-to-text:", err);
    res.status(500).json({ ok: false, error: "Error transcribiendo el audio." });
  }
});

// ---------- ARRANCAR SERVIDOR ----------
const PORT = process.env.PORT || process.env.AI_SERVER_PORT || 4000;

app.listen(PORT, "0.0.0.0", () => {
  console.log(`AI server listening on port ${PORT}`);
});
