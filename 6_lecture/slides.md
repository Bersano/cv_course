---
slideNumber: true
---

# GAN и диффузионные модели

## Генеративные методы в компьютерном зрении

---
 
## Где "они" на карте генеративных моделей

<br>

| Семейство | Идея | Примеры |
|---|---|---|
| Авторегрессионные | $p(x)=\prod p(x_i\mid x_{<i})$ | PixelCNN, PixelRNN, Parti |
| VAE | Evidence Lower Bound (ELBO), латентное пространство | VAE (2013), VQ-VAE |
| GAN | "игра" генератора и дискриминатора | DCGAN, StyleGAN |
| Диффузии | обучаемое удаление шума | Denoising Diffusion Probabilistic Models (DDPM), Stable Diffusion |

---
 
## GAN: идея и математика

<br>

Goodfellow et al., 2014 (Монреаль, лаборатория Bengio)

<br>

$$
\min_G \max_D \; \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
$$

- Оптимальный дискриминатор: $D^*(x)=\dfrac{p_{data}(x)}{p_{data}(x)+p_g(x)}$
- При $D^*$ задача сводится к минимизации дивергенции Йенсена-Шеннона (Jensen-Shannon Divergence - JSD)
- Нет явного правдоподобия, генерация за один прямой проход

---

## Архитектура GAN: два конкурирующих модуля

<br>

```mermaid
flowchart LR
    Z["Шум z ~ N(0,I)"] --> G["Generator G"]
    G --> XG["Синтетическое изображение"]
    XR["Реальное изображение x"] --> D["Discriminator D"]
    XG --> D
    D --> P["Вероятность real / fake"]
```

- **Генератор** преобразует простой источник случайности в изображение
- **Дискриминатор** оценивает, похоже ли изображение на данные обучающей выборки. Бинарный классификатор
- Обе сети обучаются одновременно, но решают конкурирующие задачи

---

## GAN на PyTorch: модели

<table>
<tr>
<td>

```python
latent_dim = 100

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 784),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z).view(-1, 1, 28, 28)
```

</td>
<td>

```python
# latent_dim = 100

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.net(x)
```
</td>
</tr>
</table>


Criterion `BCEWithLogitsLoss` численно устойчиво объединяет sigmoid и бинарную кросс-энтропию

---

## GAN на PyTorch: цикл обучения

<table>
<tr>
<td>

```python
G = Generator().to(device)
D = Discriminator().to(device)

criterion = nn.BCEWithLogitsLoss()

opt_G = torch.optim.Adam(
    G.parameters(), 
    lr=2e-4, 
    betas=(0.5, 0.999)
)
opt_D = torch.optim.Adam(
    D.parameters(), 
    lr=2e-4, 
    betas=(0.5, 0.999)
)
```

</td>
<td>

```python
for epoch in range(30):
    for real, _ in loader:
        real = real.to(device)
        n = real.size(0)
        ones = torch.ones(n, 1, device=device)
        zeros = torch.zeros(n, 1, device=device)

        # Шаг D
        z = torch.randn(n, latent_dim, device=device)
        fake = G(z)
        loss_D = (criterion(D(real), ones)
                  + criterion(D(fake.detach()), zeros))
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # Шаг G: хотим, чтобы D считал fake настоящими
        z = torch.randn(n, latent_dim, device=device)
        loss_G = criterion(D(G(z)), ones)
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    print(f"{epoch+1:02d}: D={loss_D.item():.3f}, G={loss_G.item():.3f}")
```
</td>
</tr>
</table>

---
 
## GAN: хронология

| Год | Работа | Вклад |
|---|---|---|
| 2014 | GAN; cGAN (Conditional GAN) - можно указать сгенировать, например, конкретную цифру | идея; условная генерация |
| 2015 | DCGAN (Deep Convolutional GAN) | сверточные архитектурные рецепты |
| 2016 | pix2pix | парный image-to-image |
| 2017 | WGAN (Wasserstein GAN), CycleGAN (преобразования изображений между двумя доменами без необходимости иметь парные изображения), ProGAN (Progressive Growing) | стабильность; непарный перенос; рост разрешения |
| 2018 | BigGAN (Масштабируемая cGAN), StyleGAN (использование отдельного латентного пространства стилей) | масштаб на ImageNet; контроль стиля |

---

## GAN: хронология

| Год | Работа | Вклад |
|---|---|---|
| 2019 | StyleGAN2; SPADE/GauGAN | устранение артефактов; семантические карты |
| 2020-21 | StyleGAN2-ADA; StyleGAN3 | обучение на малых данных; alias-free |

К 2021 году лица на FFHQ у StyleGAN почти неотличимы от реальных. Затем пришла диффузия
 
---
 
## GAN: проблемы и метрики

**Проблемы:**
- Нестабильность обучения, баланс $G$ и $D$
- Mode collapse. Генератор начинает создавать небольшое разнообразие похожих изображений вместо того, чтобы покрывать всё многообразие обучающих данных
- Исчезающие градиенты. Если дискриминатор становится слишком сильным и легко отличает реальные изображения от сгенерированных, генератор может получать очень слабый обучающий сигнал. В результате его обучение замедляется или практически останавливается
- Нет likelihood, сложно сравнивать модели. GAN напрямую не задаёт явную вероятность $p(x)$ для изображения, поэтому нельзя просто вычислить log-likelihood и сравнить модели по этой метрике. Приходится использовать косвенные метрики, например FID и Inception Score
- Плохо масштабируются на разнообразные данные. При увеличении сложности и разнообразия датасета GAN сложнее обучать стабильно: генератор может игнорировать редкие типы объектов, терять разнообразие и испытывать проблемы с балансом между генератором и дискриминатором

---

## GAN: проблемы и метрики

**Метрики:**
- **Inception Score (IS), 2016**. Оценка качества и разнообразия сгенерированных изображений с помощью классификатора Inception: хорошие изображения должны уверенно относиться к определённым классам, а совокупность изображений - охватывать много разных классов. НО: IS не сравнивает генерацию напрямую с реальными изображениями и может не заметить некоторые виды артефактов
- **Fréchet Inception Distance (FID), 2017**. Сравнивает распределения признаков реальных и сгенерированных изображений, извлечённых сетью Inception, аппроксимируя их гауссианами. Чем меньше FID, тем ближе распределения и, как правило, выше качество генерации. Реализация FID чувствительна к ресайзу и JPEG
- **Precision/Recall для генеративных моделей, 2019**. Разделяет оценку генерации на два аспекта: Precision показывает, насколько сгенерированные изображения похожи на реальные и качественные, а Recall - насколько хорошо генератор покрывает разнообразие реальных данных. Это помогает отдельно выявлять плохое качество генерации и mode collapse

---
 
## Диффузия: идея и математика

Прямой процесс постепенно зашумляет данные, обратный учится их восстанавливать

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\quad \varepsilon\sim\mathcal N(0,I)
$$

$$
\mathcal L_{simple}=\mathbb E_{x_0,\varepsilon,t}\,\big\|\varepsilon-\varepsilon_\theta(x_t,t)\big\|^2
$$

- Обучение: простая регрессия шума, стабильно и без "игры"
- Сэмплирование: 
    - сотни шагов для DDPM (Denoising Diffusion Probabilistic Models)
    - десятки для DDIM (Denoising Diffusion Implicit Models) или для DPM-Solver (Diffusion Probabilistic Model Solver)
- Связь с score matching: $\varepsilon_\theta \propto -\sigma_t \nabla_x\log p_t(x)$ как оценка направления, в котором необходимо изменить зашумленное изображение, чтобы приблизиться к более высокой вероятности естесственных изображений
- Непрерывный взгляд (Continuous-time view): SDE (Stochastic Differential Equation) и probability flow ODE (Song et al., 2021)

---

## Диффузия: хронология

<br>

| Год | Работа | Вклад |
|---|---|---|
| 2015 | Sohl-Dickstein et al. | диффузия из неравновесной термодинамики |
| 2019 | Noise Conditional Score Networks, NCSN (Song, Ermon) | score matching + Langevin dynamics |
| 2020 | DDPM (Ho, Jain, Abbeel); DDIM | качество уровня GAN; ускоренный сэмплинг |
| 2021 | Score SDE; Improved DDPM; GLIDE (text-conditioned diffusion model) | единая теория; classifier guidance; текстовое условие |

---

## Диффузия: хронология

<br>

| Год | Работа | Вклад |
|---|---|---|
| 2022 | DALL-E 2; Imagen; Latent Diffusion / Stable Diffusion (VAE Encoder сжимает изображение, Diffusion Model генерирует латентное представление, VAE Decoder восстанавливает изображение) | тексты в картинки, латентное пространство, дизайн-пространство |
| 2022-23 | DreamBooth, ControlNet, LoRA; DiT как архитектурный backbone (замена U-Net архитектурой Transformer); Consistency Models | персонализация, контроль, трансформеры, 1-4 шага |
| 2024 | Sora + Veo (закрытые видео генеративные модели); Stable Diffusion 3 (Multimodal Diffusion Transformer - MMDiT, rectified flow); FLUX.1;  | видео, flow matching, новая волна открытых моделей |

---
 
## Ключевые техники

<br>

- **Classifier-free guidance** (Ho, Salimans): $\tilde\varepsilon=\varepsilon(x_t,\varnothing)+w\,[\varepsilon(x_t,c)-\varepsilon(x_t,\varnothing)]$
- **Latent diffusion**: диффузия в латентном пространстве автоэнкодера, дешевле в разы при том же качестве
- **Условия**: CLIP/T5-эмбеддинги через cross-attention; ControlNet и IP-Adapter для структуры и референсов
- **Backbone**: U-Net → DiT (Peebles, Xie) → MMDiT
- **Flow matching / rectified flow** (Lipman; Liu): прямые траектории, меньше шагов
- **Дистилляция**: LCM, SD-Turbo, consistency models: 1-4 шага

---

## Forward process: зашумление данных

<br>

На каждом шаге к изображению добавляется небольшой гауссовский шум:

$$
q(x_t\mid x_{t-1}) =
\mathcal{N}(\sqrt{\alpha_t}x_{t-1},\beta_t I),
\qquad \alpha_t=1-\beta_t
$$

<br>

Благодаря композиции гауссовских переходов можно получить $x_t$ напрямую:

$$
q(x_t\mid x_0)=
\mathcal{N}(\sqrt{\bar{\alpha}_t}x_0,
(1-\bar{\alpha}_t)I)
$$

$$
x_t=\sqrt{\bar{\alpha}_t}x_0+
\sqrt{1-\bar{\alpha}_t}\varepsilon
$$

где $(\bar{\alpha}_t=\prod_{s=1}^{t}\alpha_s)$

---

## Forward process: визуализация на MNIST

```python
x0, label = ds[0]
x0 = x0.unsqueeze(0)

T = 1000
beta = torch.linspace(1e-4, 0.02, T)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)

def add_noise(x0, t):
    eps = torch.randn_like(x0)
    xt = alpha_bar[t].sqrt() * x0 + (1-alpha_bar[t]).sqrt() * eps
    return xt, eps

steps = [0, 100, 300, 600, 999]
fig, axes = plt.subplots(1, len(steps), figsize=(12, 2.5))
for ax, t in zip(axes, steps):
    xt, _ = add_noise(x0, t)
    ax.imshow(xt.squeeze(), cmap="gray")
    ax.set_title(f"t={t}")
    ax.axis("off")
plt.show()
```

---

## Forward process: визуализация на MNIST

<br>

При росте $t$ информация об исходном изображении постепенно теряется.

<img src='./imgs/add_noise.png'>

---

## Reverse process: обучение удалению шума

Модель получает пару $(x_t,t)$ и предсказывает добавленный шум:

$$
\varepsilon_\theta(x_t,t)
$$

Оптимизируем простую функцию потерь:

$$
L_{\text{simple}}=
\mathbb{E}_{x_0,t,\varepsilon}
\left[
\|\varepsilon-\varepsilon_\theta(x_t,t)\|_2^2
\right]
$$

---

## Reverse process: обучение удалению шума

<br>

```mermaid
flowchart LR
    X["x₀: реальное изображение"] --> N["Добавить шум по t"]
    E["ε: известный шум"] --> N
    N --> XT["xₜ"]
    XT --> U["U-Net(xₜ, t)"]
    T["t"] --> U
    U --> EP["Предсказание εθ"]
    EP --> L["MSE(ε, εθ)"]
    E --> L
```

Сеть обучается предсказывать шум, но при генерации используется её предсказание для перехода к менее зашумлённому состоянию

---

## U-Net в диффузионной модели

<br>

- Encoder уменьшает пространственное разрешение и извлекает признаки
- Bottleneck обрабатывает признаки на низком разрешении
- Decoder восстанавливает пространственную структуру
- Skip connections передают детали между уровнями
- Time embedding сообщает сети текущий уровень шума
- Attention помогает моделировать дальние зависимости

<br>

```mermaid
flowchart LR
    X["Зашумлённое изображение xₜ"] --> E1["Encoder block"]
    E1 --> E2["Downsample"]
    E2 --> B["Bottleneck + Attention"]
    B --> D1["Upsample + Skip"]
    D1 --> D2["Decoder block"]
    D2 --> O["Предсказание шума"]
    T["Time embedding t"] --> E1
    T --> B
    T --> D2
```

U-Net — распространённый, но не единственный backbone

---

## Stable Diffusion: pipeline целиком

<br>

```mermaid
flowchart LR
    P["Prompt"] --> TE["Text encoder"]
    TE --> C["Text embeddings"]
    Z["Latent noise"] --> U["Denoising U-Net"]
    C --> U
    S["Scheduler"] <--> U
    U --> Z2["Denoised latent"]
    Z2 --> V["VAE decoder"]
    V --> I["RGB image"]
```

- Text encoder (CLIP text encoder, например) переводит prompt в представление, используемое моделью
- U-Net выполняет предсказание шума в латентном пространстве
- Scheduler определяет последовательность шагов обратного процесса
- VAE decoder переводит латентное представление в изображение

**Ключевая идея Latent Diffusion:** диффузия выполняется не в полном RGB-разрешении, а в более компактном латентном пространстве

---

## Практика: генерация изображения через Diffusers

Пример для GPU с поддержкой fp16. На CPU следуюет использовать fp32 (со всеми вытекающими последствиями в виде скорости):

```python
import torch
from diffusers import StableDiffusionPipeline

model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(
    model_id, torch_dtype=torch.float16
).to("cuda")

generator = torch.Generator("cuda").manual_seed(1234)

image = pipe(
    "A photorealistic futuristic city at sunset, "
    "cinematic lighting, detailed architecture",
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=generator
).images[0]

image.save("generated_city.png")
```

! Перед использованием в продуктиве проверьте лицензию модели

---

## Как параметры влияют на результат

<br>

| Параметр | Что меняет | Что исследовать |
|---|---|---|
| `num_inference_steps` | Число шагов sampler | 10 / 30 / 50 |
| `guidance_scale` | Силу следования prompt | 3 / 7.5 / 12 |
| `seed` | Конкретную случайную траекторию | 3 разных seed |
| `negative_prompt` | Нежелательные признаки | С ним и без него |

Эффект от увеличения числа шагов не всегда улучшит изображение. Зависит от scheduler, модели и задачи. Больше шагов обычно увеличивает время, но не гарантирует пропорционального улучшения качества

---

## Classifier-Free Guidance

<br>

Условное и безусловное предсказания объединяются:

$$
\tilde{\varepsilon}_\theta =
\varepsilon_\theta(x_t,\varnothing)
+w\left[
\varepsilon_\theta(x_t,c)-
\varepsilon_\theta(x_t,\varnothing)
\right]
$$

- $c$ — условие, например текстовое описание
- $w$ — коэффициент guidance
- Больший $w$ обычно усиливает соответствие условию, но может ухудшить естественность или разнообразие

CFG не является отдельным классификатором, который обязательно запускается во время генерации

---

## GAN и Diffusion: сравниваем не только картинки

| Критерий | GAN | Diffusion |
|---|---|---|
| Обучение | Состязательная оптимизация | Предсказание шума |
| Генерация | Обычно один forward pass | Несколько шагов sampler |
| Типичная трудность | Нестабильность, mode collapse | Стоимость сэмплирования |
| Покрытие распределения | Может быть неполным | Часто лучшее покрытие |
| Условия | cGAN и специальные механизмы | Guidance, cross-attention |
| Применение | Быстрый синтез, лица, image-to-image | Text-to-image, редактирование, генерация |

Это не универсальное соревнование "кто лучше". Выбор зависит от требований к скорости, управляемости, разнообразию и вычислительным ресурсам

---

## Как корректно сравнивать генеративные модели

Для честного сравнения необходимо зафиксировать:

 - Один и тот же датасет и preprocessing
 - Сопоставимое число генерируемых изображений
 - Одинаковое разрешение
 - Аппаратную платформу и способ измерения времени
 - Seed и конфигурацию эксперимента, где это применимо

**FID:**

$$
FID = \|\mu_r-\mu_g\|_2^2 +
Tr\left(\Sigma_r+\Sigma_g-
2(\Sigma_r\Sigma_g)^{1/2}\right)
$$

- Сравниваются гауссовские аппроксимации признаков реальных и сгенерированных изображений
- Меньшее значение обычно лучше
- FID зависит от preprocessing, feature extractor и размера выборки

**Precision** оценивает реалистичность образцов, **Recall** - покрытие разнообразия

---

## ControlNet: структурное управление генерацией

<br>

- Дополнительная ветвь принимает карту границ, глубины, позу или сегментацию
- Условие помогает сохранять геометрию и композицию
- Это пример соединения генеративной модели с представлениями компьютерного зрения

**Примеры условий:** Canny edges, depth map, pose skeleton, segmentation map.

---

## LoRA: параметрически эффективная адаптация

<br>

Вместо полного обновления матрицы весов $W$ добавляется низкоранговое обновление:

$$
W' = W + \Delta W,\qquad
\Delta W = BA
$$

где ранг $BA$ существенно меньше размерности исходной матрицы

- Меньше обучаемых параметров
- Удобно адаптировать модель под стиль, объект или домен
- Базовые веса можно оставить замороженными

---

## DiT: Diffusion Transformer

<br>

- Вместо U-Net используется Transformer-backbone
- Изображение или латентное представление разбивается на patches
- Transformer обрабатывает последовательность токенов
- Условия и временной шаг внедряются в блоки сети

**Главная идея:** архитектурные принципы Transformer можно масштабировать и применять к диффузионному моделированию

---

## Итоги

<br>

GAN показали, что реалистичный синтез возможен

Диффузия сделала его стабильным, управляемым и масштабируемым
