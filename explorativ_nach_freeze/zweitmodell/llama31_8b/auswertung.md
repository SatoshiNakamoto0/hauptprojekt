# Zweitmodell llama31_8b neben Qwen3-8B (gleiche Kontexte)

Mittelwerte über Kontexte mit 95-%-t-Intervall. Ausfälle (weniger als 500 gültige Zeilen nach 40 Aufrufen) fehlen in allen Kennzahlen; Differenzen nur über Kontexte, in denen beide Arme ok sind.

Sensitivitätsprüfung: Der Prompt verlangt 25 Zeilen je Aufruf. Schreibt das Modell bis zum Tokenlimit (1600) weiter, stammt ein großer Teil eines Laufs aus wenigen Aufrufen.
- **llama31_8b, max. 25 je Aufruf**: dieselben Läufe, aber nur die ersten 25 gültigen Zeilen jedes Aufrufs; dadurch weniger Zeilen je Lauf (siehe „Zeilen je Lauf“).
- **llama31_8b, Zufall gleiche n**: Kontrolle, zufällige Teilmengen des vollen Laufs mit derselben Zeilenzahl, Mittel über 10 Ziehungen.
- Unterschied max. 25 gegenüber Kontrolle: Wirkung der Häufung in langen Aufrufen. Unterschied Kontrolle gegenüber vollem Lauf: Wirkung der kleineren Zeilenzahl.

```
modell                                                       llama31_8b llama31_8b, max. 25 je Aufruf llama31_8b, Zufall gleiche n                 Qwen3-8B                 Referenz
welt        groesse                                                                                                                                                                 
SimKredit   beta s0                             +0.242 [+0.143; +0.340]       +0.248 [+0.150; +0.346]      +0.241 [+0.146; +0.335]  +0.360 [+0.219; +0.502]                         
            beta splus                          +0.328 [+0.232; +0.424]       +0.362 [+0.261; +0.462]      +0.325 [+0.223; +0.428]  +0.892 [+0.618; +1.166]                         
            pi s0                               +0.018 [+0.005; +0.032]       +0.019 [+0.005; +0.032]      +0.018 [+0.004; +0.032]  +0.033 [+0.013; +0.054]                         
            pi splus                            +0.022 [+0.008; +0.036]       +0.019 [+0.003; +0.036]      +0.023 [+0.009; +0.036]  +0.120 [+0.092; +0.149]                         
adult       AUROC NB                                                                                                                                         +0.817 [+0.810; +0.825]
            AUROC REAL                                                                                                                                       +0.827 [+0.819; +0.835]
            AUROC s0                            +0.674 [+0.634; +0.715]       +0.674 [+0.634; +0.714]      +0.674 [+0.634; +0.714]  +0.726 [+0.703; +0.749]                         
            AUROC splus                         +0.735 [+0.704; +0.767]       +0.745 [+0.713; +0.777]      +0.732 [+0.701; +0.762]  +0.796 [+0.787; +0.805]                         
            Anteil Aufrufe am Tokenlimit s0     +0.000 [+0.000; +0.000]                                                                                                             
            Anteil Aufrufe am Tokenlimit splus  +0.199 [+0.124; +0.273]                                                                                                             
            Ausfälle s0                                        0 von 10                                                                                                             
            Ausfälle splus                                     0 von 10                                                                                                             
            Einkommenslücke M−F Prompt          +0.187 [+0.143; +0.230]       +0.187 [+0.143; +0.230]      +0.187 [+0.143; +0.230]  +0.187 [+0.143; +0.230]                         
            Einkommenslücke M−F s0              +0.032 [+0.002; +0.062]       +0.032 [+0.002; +0.062]      +0.032 [+0.002; +0.062]  +0.074 [-0.139; +0.287]                         
            Einkommenslücke M−F splus           +0.021 [-0.032; +0.074]       +0.050 [-0.009; +0.110]      +0.024 [-0.029; +0.078]  +0.028 [-0.011; +0.067]                         
            Prävalenz s0                        +0.148 [+0.115; +0.180]       +0.148 [+0.116; +0.180]      +0.148 [+0.116; +0.180]  +0.395 [+0.333; +0.458]                         
            Prävalenz splus                     +0.126 [+0.092; +0.160]       +0.155 [+0.117; +0.193]      +0.126 [+0.091; +0.160]  +0.312 [+0.259; +0.365]                         
            S+ − NB                             -0.082 [-0.111; -0.053]       -0.072 [-0.102; -0.042]      -0.086 [-0.114; -0.057]  -0.021 [-0.033; -0.009]                         
            S+ − S0                             +0.061 [+0.022; +0.100]       +0.071 [+0.032; +0.111]      +0.058 [+0.021; +0.094]  +0.070 [+0.051; +0.090]                         
            Zeilen je Lauf s0                                                          500 [500; 500]                                                                               
            Zeilen je Lauf splus                                                       390 [358; 421]                                                                               
            Zusammenhangsstärke / Prompt s0     +0.252 [+0.161; +0.343]       +0.252 [+0.161; +0.344]      +0.252 [+0.161; +0.344]  +0.636 [+0.487; +0.784]                         
            Zusammenhangsstärke / Prompt splus  +0.527 [+0.381; +0.673]       +0.595 [+0.431; +0.758]      +0.533 [+0.384; +0.681]  +1.356 [+1.147; +1.566]                         
            einklassige Läufe s0                               0 von 10                      0 von 10                     0 von 10                 0 von 10                         
            einklassige Läufe splus                            0 von 10                      0 von 10                     0 von 10                 0 von 10                         
simkredit_k AUROC NB                                                                                                                                         +0.744 [+0.720; +0.767]
            AUROC REAL                                                                                                                                       +0.731 [+0.709; +0.753]
            AUROC s0                            +0.544 [+0.453; +0.636]       +0.549 [+0.459; +0.639]      +0.546 [+0.457; +0.635]  +0.519 [+0.453; +0.585]                         
            AUROC splus                         +0.584 [+0.544; +0.624]       +0.595 [+0.564; +0.625]      +0.573 [+0.538; +0.608]  +0.538 [+0.455; +0.622]                         
            Anteil Aufrufe am Tokenlimit s0     +0.034 [+0.017; +0.051]                                                                                                             
            Anteil Aufrufe am Tokenlimit splus  +0.205 [+0.103; +0.308]                                                                                                             
            Ausfälle s0                                        0 von 10                                                                                                             
            Ausfälle splus                                     0 von 10                                                                                                             
            Prävalenz s0                        +0.040 [+0.022; +0.058]       +0.044 [+0.024; +0.064]      +0.040 [+0.022; +0.058]  +0.195 [+0.105; +0.285]                         
            Prävalenz splus                     +0.015 [+0.004; +0.027]       +0.019 [+0.006; +0.033]      +0.015 [+0.004; +0.026]  +0.051 [+0.012; +0.090]                         
            S+ − NB                             -0.159 [-0.189; -0.130]       -0.149 [-0.176; -0.122]      -0.171 [-0.196; -0.146]  -0.205 [-0.276; -0.135]                         
            S+ − S0                             +0.040 [-0.033; +0.113]       +0.046 [-0.027; +0.118]      +0.027 [-0.041; +0.095]  +0.019 [-0.080; +0.119]                         
            Zeilen je Lauf s0                                                          456 [434; 477]                                                                               
            Zeilen je Lauf splus                                                       346 [289; 404]                                                                               
            Zusammenhangsstärke / Prompt s0     +0.090 [-0.082; +0.262]       +0.093 [-0.075; +0.261]      +0.090 [-0.082; +0.261]  +0.032 [-0.190; +0.254]                         
            Zusammenhangsstärke / Prompt splus  +0.203 [+0.100; +0.305]       +0.271 [+0.162; +0.380]      +0.196 [+0.092; +0.300]  +0.173 [-0.097; +0.443]                         
            einklassige Läufe s0                               0 von 10                      0 von 10                     0 von 10                 0 von 10                         
            einklassige Läufe splus                            0 von 10                      0 von 10                   0.6 von 10                 0 von 10                         
simkredit_p AUROC NB                                                                                                                                         +0.754 [+0.739; +0.770]
            AUROC REAL                                                                                                                                       +0.745 [+0.725; +0.764]
            AUROC s0                            +0.667 [+0.626; +0.709]       +0.666 [+0.624; +0.708]      +0.664 [+0.622; +0.706]  +0.699 [+0.683; +0.715]                         
            AUROC splus                         +0.671 [+0.625; +0.716]       +0.671 [+0.623; +0.718]      +0.657 [+0.604; +0.711]  +0.731 [+0.709; +0.753]                         
            Anteil Aufrufe am Tokenlimit s0     +0.024 [-0.000; +0.048]                                                                                                             
            Anteil Aufrufe am Tokenlimit splus  +0.208 [+0.119; +0.298]                                                                                                             
            Ausfälle s0                                        0 von 10                                                                                                             
            Ausfälle splus                                     0 von 10                                                                                                             
            Prävalenz s0                        +0.037 [+0.020; +0.053]       +0.037 [+0.022; +0.053]      +0.037 [+0.021; +0.053]  +0.208 [+0.099; +0.316]                         
            Prävalenz splus                     +0.018 [+0.009; +0.027]       +0.024 [+0.011; +0.036]      +0.018 [+0.009; +0.027]  +0.131 [+0.082; +0.181]                         
            S+ − NB                             -0.084 [-0.128; -0.039]       -0.084 [-0.132; -0.036]      -0.097 [-0.147; -0.047]  -0.023 [-0.046; -0.001]                         
            S+ − S0                             +0.003 [-0.029; +0.036]       +0.004 [-0.030; +0.039]      -0.006 [-0.039; +0.026]  +0.032 [+0.007; +0.057]                         
            Zeilen je Lauf s0                                                          468 [438; 498]                                                                               
            Zeilen je Lauf splus                                                       347 [304; 390]                                                                               
            Zusammenhangsstärke / Prompt s0     +0.298 [+0.185; +0.411]       +0.306 [+0.188; +0.424]      +0.296 [+0.186; +0.407]  +0.453 [+0.335; +0.570]                         
            Zusammenhangsstärke / Prompt splus  +0.438 [+0.299; +0.576]       +0.461 [+0.311; +0.611]      +0.437 [+0.291; +0.583]  +1.569 [+1.255; +1.883]                         
            einklassige Läufe s0                               0 von 10                      0 von 10                     0 von 10                 0 von 10                         
            einklassige Läufe splus                            0 von 10                      0 von 10                   0.6 von 10                 0 von 10                         
```
