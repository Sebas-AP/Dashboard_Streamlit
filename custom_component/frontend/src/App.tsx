import React, { useEffect, useState, useRef } from "react"
import { withStreamlitConnection, Streamlit } from "streamlit-component-lib"
import type { ComponentProps } from "streamlit-component-lib"
import { 
  Activity, 
  Droplet, 
  Percent, 
  Compass, 
  Award, 
  ShieldAlert, 
  Sparkles, 
  Flame, 
  Gauge, 
  Zap, 
  Layers
} from 'lucide-react'

// Define interfaces for component arguments
interface WineData {
  [key: string]: number;
}

interface TargetAverages {
  good: { [key: string]: number };
  bad: { [key: string]: number };
}

interface ComponentArgs {
  wine_data: WineData;
  wine_index: number;
  target_averages: TargetAverages;
}

// Map features to their min/max values, label, unit, and icon
const featureConfig: { 
  [key: string]: { 
    min: number; 
    max: number; 
    label: string; 
    unit: string; 
    icon: React.ComponentType<any>;
    color: string;
  } 
} = {
  'fixed acidity': { min: 4.0, max: 16.0, label: 'Acidez Fija', unit: 'g/dm³', icon: Activity, color: '#38bdf8' },
  'volatile acidity': { min: 0.1, max: 1.6, label: 'Acidez Volátil', unit: 'g/dm³', icon: Zap, color: '#fb7185' },
  'citric acid': { min: 0.0, max: 1.0, label: 'Ácido Cítrico', unit: 'g/dm³', icon: Droplet, color: '#2dd4bf' },
  'residual sugar': { min: 0.5, max: 16.0, label: 'Azúcar Residual', unit: 'g/dm³', icon: Layers, color: '#e879f9' },
  'chlorides': { min: 0.01, max: 0.6, label: 'Cloruros', unit: 'g/dm³', icon: Droplet, color: '#a78bfa' },
  'free sulfur dioxide': { min: 1.0, max: 75.0, label: 'SO₂ Libre', unit: 'mg/dm³', icon: Compass, color: '#2dd4bf' },
  'total sulfur dioxide': { min: 5.0, max: 300.0, label: 'SO₂ Total', unit: 'mg/dm³', icon: Compass, color: '#38bdf8' },
  'density': { min: 0.990, max: 1.005, label: 'Densidad', unit: 'g/cm³', icon: Gauge, color: '#94a3b8' },
  'pH': { min: 2.7, max: 4.2, label: 'pH', unit: '', icon: Activity, color: '#34d399' },
  'sulphates': { min: 0.3, max: 2.0, label: 'Sulfatos', unit: 'g/dm³', icon: Flame, color: '#f87171' },
  'alcohol': { min: 8.0, max: 15.0, label: 'Alcohol', unit: '% vol', icon: Percent, color: '#c084fc' }
}

function WineComparisonCard({ args }: ComponentProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const [comparisonTarget, setComparisonTarget] = useState<'good' | 'bad' | 'both'>('both')

  // Destructure arguments from Streamlit
  const { wine_data, wine_index, target_averages } = args as ComponentArgs

  // Automatically adjust Streamlit iframe height
  useEffect(() => {
    if (containerRef.current) {
      const height = containerRef.current.scrollHeight
      Streamlit.setFrameHeight(height + 20)
    }
  }, [wine_data, comparisonTarget])

  if (!wine_data || !target_averages) {
    return (
      <div style={{ color: "#ef4444", padding: "20px", textAlign: "center", background: "#0b0f19", borderRadius: "12px", boxShadow: "inset 0 0 15px rgba(6, 182, 212, 0.15)" }}>
        Cargando telemetría química...
      </div>
    )
  }

  const quality = wine_data['quality']
  const isGoodQuality = quality >= 6

  // Function to normalize a value between 0 and 100 for visual progress bar
  const getPercentage = (key: string, val: number) => {
    const config = featureConfig[key]
    if (!config) return 0
    const pct = ((val - config.min) / (config.max - config.min)) * 100
    return Math.min(Math.max(pct, 0), 100)
  }

  // Calculate Euclidean similarity to the Good and Bad averages
  let similarityToGood = 50
  let similarityToBad = 50
  
  try {
    let sumSqGood = 0
    let sumSqBad = 0
    let count = 0

    Object.keys(featureConfig).forEach(key => {
      const val = wine_data[key]
      const avgGood = target_averages.good[key]
      const avgBad = target_averages.bad[key]

      if (val !== undefined && avgGood !== undefined && avgBad !== undefined) {
        const normVal = getPercentage(key, val) / 100
        const normGood = getPercentage(key, avgGood) / 100
        const normBad = getPercentage(key, avgBad) / 100

        sumSqGood += Math.pow(normVal - normGood, 2)
        sumSqBad += Math.pow(normVal - normBad, 2)
        count++
      }
    })

    if (count > 0) {
      const distGood = Math.sqrt(sumSqGood)
      const distBad = Math.sqrt(sumSqBad)
      const totalDist = distGood + distBad
      if (totalDist > 0) {
        similarityToGood = (distBad / totalDist) * 100
        similarityToBad = (distGood / totalDist) * 100
      }
    }
  } catch (err) {
    console.error("Error calculating similarities", err)
  }

  return (
    <div 
      ref={containerRef} 
      className="card-container"
      style={{
        background: "linear-gradient(135deg, #0b0f19 0%, #030712 100%)",
        color: "#f3f4f6",
        borderRadius: "16px",
        padding: "24px",
        fontFamily: "'Roboto', 'Inter', -apple-system, sans-serif",
        boxShadow: "inset 0 0 20px rgba(6, 182, 212, 0.15)",
        border: "none",
      }}
    >
      {/* Header section */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "20px", borderBottom: "1px solid #1e293b", paddingBottom: "16px" }}>
        <div>
          <span style={{ fontSize: "0.8rem", textTransform: "uppercase", letterSpacing: "0.1em", color: "#06b6d4", fontWeight: 700 }}>
            ANÁLISIS DE PERFIL QUÍMICO
          </span>
          <h2 style={{ margin: "4px 0 0 0", fontSize: "1.4rem", fontWeight: 700, color: "#ffffff" }}>
            Muestra de Vino #{wine_index}
          </h2>
        </div>
        
        {/* Quality indicator badge */}
        <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: "0.75rem", color: "#9ca3af" }}>Calidad Real</div>
            <div style={{ fontSize: "1.3rem", fontWeight: 700, color: isGoodQuality ? "#10b981" : "#ef4444" }}>
              {quality} <span style={{ fontSize: "0.85rem", fontWeight: 500, color: "#9ca3af" }}>/ 10</span>
            </div>
          </div>
          <div 
            style={{
              padding: "10px",
              borderRadius: "10px",
              background: "rgba(31, 41, 55, 0.5)",
              border: "1px solid rgba(255, 255, 255, 0.05)",
              color: isGoodQuality ? "#10b981" : "#ef4444",
              display: "flex",
              alignItems: "center",
              justifyContent: "center"
            }}
          >
            {isGoodQuality ? <Award size={22} strokeWidth={2} /> : <ShieldAlert size={22} strokeWidth={2} />}
          </div>
        </div>
      </div>

      {/* Similarity & AI Insights */}
      <div 
        style={{
          background: "rgba(15, 23, 42, 0.6)",
          borderRadius: "12px",
          padding: "16px",
          marginBottom: "24px",
          boxShadow: "inset 0 0 10px rgba(6, 182, 212, 0.08)",
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: "20px",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "6px", marginBottom: "8px" }}>
            <Sparkles size={15} color="#06b6d4" strokeWidth={2} />
            <span style={{ fontSize: "0.85rem", fontWeight: 600, color: "#9ca3af" }}>Similitud Perfil Premium</span>
          </div>
          <div style={{ fontSize: "1.8rem", fontWeight: 700, color: "#ffffff", margin: "4px 0", display: "flex", alignItems: "baseline", gap: "8px" }}>
            <span>{similarityToGood.toFixed(1)}%</span>
            <span style={{ fontSize: "0.8rem", color: "#6b7280", fontWeight: 500 }}>vs {similarityToBad.toFixed(1)}% estándar</span>
          </div>
          <div style={{ height: "6px", background: "#1e293b", borderRadius: "3px", overflow: "hidden" }}>
            <div style={{ width: `${similarityToGood}%`, height: "100%", background: "linear-gradient(to right, #0891b2, #06b6d4)", borderRadius: "3px" }}></div>
          </div>
          <p style={{ margin: "8px 0 0 0", fontSize: "0.75rem", color: "#9ca3af", lineHeight: "1.3" }}>
            Distancia matemática relativa a los promedios establecidos de alta calidad.
          </p>
        </div>

        <div style={{ borderLeft: "1px solid #1e293b", paddingLeft: "20px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "6px", marginBottom: "8px" }}>
            <Award size={15} color="#06b6d4" strokeWidth={2} />
            <span style={{ fontSize: "0.85rem", fontWeight: 600, color: "#9ca3af" }}>Diagnóstico del Modelo</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", marginTop: "6px" }}>
            <span style={{ 
              display: "inline-block", 
              padding: "4px 10px", 
              borderRadius: "6px", 
              fontSize: "0.75rem", 
              fontWeight: 700,
              background: isGoodQuality ? "rgba(16, 185, 129, 0.1)" : "rgba(239, 68, 68, 0.1)",
              color: isGoodQuality ? "#10b981" : "#ef4444",
              border: `1px solid ${isGoodQuality ? "rgba(16, 185, 129, 0.2)" : "rgba(239, 68, 68, 0.2)"}`
            }}>
              {isGoodQuality ? "CLASIFICACIÓN PREMIUM" : "CLASIFICACIÓN ESTÁNDAR"}
            </span>
          </div>
          <p style={{ margin: "10px 0 0 0", fontSize: "0.75rem", color: "#9ca3af", lineHeight: "1.3" }}>
            {isGoodQuality 
              ? "Equilibrio molecular óptimo coincidente con los criterios de las mejores cosechas."
              : "Parámetros subóptimos observados. Desviaciones de características detectadas."
            }
          </p>
        </div>
      </div>

      {/* Comparison Target Selector */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "16px" }}>
        <span style={{ fontSize: "0.8rem", color: "#9ca3af", fontWeight: 600 }}>Comparar variables contra:</span>
        <div style={{ display: "flex", background: "rgba(17, 24, 39, 0.6)", padding: "3px", borderRadius: "8px", border: "1px solid rgba(255, 255, 255, 0.05)" }}>
          {(['good', 'bad', 'both'] as const).map((mode) => (
            <button
              key={mode}
              onClick={() => setComparisonTarget(mode)}
              style={{
                background: comparisonTarget === mode ? "#06b6d4" : "transparent",
                color: comparisonTarget === mode ? "#ffffff" : "#9ca3af",
                border: "none",
                padding: "4px 10px",
                borderRadius: "6px",
                fontSize: "0.75rem",
                fontWeight: 600,
                cursor: "pointer",
                transition: "all 0.15s ease",
                fontFamily: "'Roboto', sans-serif"
              }}
            >
              {mode === 'good' ? 'Promedio Premium' : mode === 'bad' ? 'Promedio Estándar' : 'Ambos'}
            </button>
          ))}
        </div>
      </div>

      {/* Features List */}
      <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
        {Object.keys(featureConfig).map((key) => {
          const config = featureConfig[key]
          const val = wine_data[key]
          const avgGood = target_averages.good[key]
          const avgBad = target_averages.bad[key]

          if (val === undefined) return null

          const valPct = getPercentage(key, val)
          const goodPct = getPercentage(key, avgGood)
          const badPct = getPercentage(key, avgBad)

          const IconComponent = config.icon

          return (
            <div key={key} style={{ background: "rgba(17, 24, 39, 0.3)", padding: "12px", borderRadius: "8px", border: "1px solid rgba(255, 255, 255, 0.02)" }}>
              {/* Feature info line */}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                  <div style={{ color: config.color, display: "flex", alignItems: "center" }}>
                    <IconComponent size={14} strokeWidth={2} />
                  </div>
                  <span style={{ fontSize: "0.85rem", fontWeight: 600, color: "#e5e7eb" }}>{config.label}</span>
                </div>
                
                <div style={{ display: "flex", gap: "12px", alignItems: "center", fontSize: "0.8rem" }}>
                  {/* Selected Wine Value */}
                  <div>
                    <span style={{ color: "#9ca3af" }}>Valor: </span>
                    <span style={{ fontWeight: 700, color: "#ffffff" }}>{val.toFixed(key === 'density' ? 4 : 2)} <span style={{ fontSize: "0.7rem", color: "#6b7280" }}>{config.unit}</span></span>
                  </div>
                  
                  {/* Reference Averages */}
                  {comparisonTarget === 'good' || comparisonTarget === 'both' ? (
                    <div style={{ borderLeft: "1px solid rgba(255, 255, 255, 0.1)", paddingLeft: "8px" }}>
                      <span style={{ color: "#10b981", fontWeight: 600 }}>★ {avgGood.toFixed(key === 'density' ? 4 : 2)}</span>
                    </div>
                  ) : null}

                  {comparisonTarget === 'bad' || comparisonTarget === 'both' ? (
                    <div style={{ borderLeft: "1px solid rgba(255, 255, 255, 0.1)", paddingLeft: "8px" }}>
                      <span style={{ color: "#ef4444", fontWeight: 600 }}>⚠ {avgBad.toFixed(key === 'density' ? 4 : 2)}</span>
                    </div>
                  ) : null}
                </div>
              </div>

              {/* Progress bar and markers */}
              <div style={{ position: "relative", height: "6px", background: "#1e293b", borderRadius: "3px", width: "100%", marginTop: "4px" }}>
                {/* Selected Wine Bar */}
                <div 
                  style={{ 
                    position: "absolute", 
                    left: 0, 
                    top: 0, 
                    height: "100%", 
                    width: `${valPct}%`, 
                    background: `linear-gradient(to right, ${config.color}99, ${config.color})`,
                    borderRadius: "3px"
                  }} 
                />

                {/* Bad Average Marker */}
                {(comparisonTarget === 'bad' || comparisonTarget === 'both') && (
                  <div 
                    title={`Prom. Estándar: ${avgBad.toFixed(2)}`}
                    style={{
                      position: "absolute",
                      left: `${badPct}%`,
                      top: "-4px",
                      width: "3px",
                      height: "14px",
                      background: "#ef4444",
                      borderRadius: "1.5px",
                      transform: "translateX(-50%)",
                      zIndex: 10,
                      boxShadow: "0 0 6px #ef4444"
                    }}
                  />
                )}

                {/* Good Average Marker */}
                {(comparisonTarget === 'good' || comparisonTarget === 'both') && (
                  <div 
                    title={`Prom. Premium: ${avgGood.toFixed(2)}`}
                    style={{
                      position: "absolute",
                      left: `${goodPct}%`,
                      top: "-4px",
                      width: "3px",
                      height: "14px",
                      background: "#10b981",
                      borderRadius: "1.5px",
                      transform: "translateX(-50%)",
                      zIndex: 10,
                      boxShadow: "0 0 6px #10b981"
                    }}
                  />
                )}
              </div>
            </div>
          )
        })}
      </div>
      
      {/* Legend Footer */}
      <div style={{ display: "flex", justifyContent: "center", gap: "20px", marginTop: "16px", borderTop: "1px solid #1e293b", paddingTop: "12px", fontSize: "0.75rem", color: "#6b7280" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <div style={{ width: "12px", height: "6px", borderRadius: "3px", background: "linear-gradient(to right, #38bdf8, #c084fc)" }}></div>
          <span>Valor del Vino Actual</span>
        </div>
        {(comparisonTarget === 'good' || comparisonTarget === 'both') && (
          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
            <div style={{ width: "3px", height: "10px", background: "#10b981", borderRadius: "1px" }}></div>
            <span>★ Prom. Premium (≥ 6)</span>
          </div>
        )}
        {(comparisonTarget === 'bad' || comparisonTarget === 'both') && (
          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
            <div style={{ width: "3px", height: "10px", background: "#ef4444", borderRadius: "1px" }}></div>
            <span>⚠ Prom. Estándar (&lt; 6)</span>
          </div>
        )}
      </div>
    </div>
  )
}

export default withStreamlitConnection(WineComparisonCard)
