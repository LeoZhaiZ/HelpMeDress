# HelpMeDress pipeline notes

This is the practical version of how the project works and how to run it. It
also covers the problems I ran into while moving from a tiny test catalog to
DeepFashion2.

uses the pretrained `openai/clip-vit-base-patch32` model to create embeddings. Preparing images,
creating vectors, and putting those vectors in Qdrant are data preparation and
inference, not training

The current pipeline is basically:


DeepFashion2 images and annotations
1. crop out each garment
2. create catalog metadata
3. check the metadata and images
4. run the crops through CLIP
5. store the vectors and metadata in Qdrant
6. search through FastAPI and Streamlit

Getting DeepFashion2 ready

For the work so far, I used `validation.zip` and
`json_for_validation.zip`. The validation file contains the images and their
annotations, while the other file tells us which consumer photos should match
which shop photos.

`train.zip` is not required for the current evaluation, but it will be needed
when I build a larger catalog or start actual fine-tuning. `test.zip` is not
needed right now.

ignore dataset on git because of size

The original images are not ideal inputs for retrieval. They often contain a
person, a background, a phone, and sometimes more than one piece of clothing.
The preparation script uses DeepFashion2's `[x1, y1, x2, y2]` bounding box to
cut out just the garment. That smaller image is what I mean by a garment
crop.

I normally test the script on a few annotations first:

```bash
python scripts/prepare_deepfashion2.py \
  --split validation \
  --source shop \
  --limit 10
```

An image can have no supported garments or more
than one garment, so the crop count will not always equal the limit.

Once the test works, this prepares every shop image in the validation split:

```bash
python scripts/prepare_deepfashion2.py \
  --split validation \
  --source shop
```

The output is going to be put in

```text
data/processed/deepfashion2_validation_shop_metadata.json
data/processed/deepfashion2_crops/validation/
```

I added the `--source` option after noticing that consumer photos and clean
shop photos were being mixed together. `--source shop` is useful for building
the searchable catalog, while `--source user` can be used when I specifically
want consumer images.

Another problem was that dress annotations were being skipped. DeepFashion2
uses category IDs 10 through 13 for different kinds of dresses, so I added all
four to the category map. The current broader categories are:

- IDs 1, 2, 5, and 6 become `top`
- IDs 3 and 4 become `outerwear`
- IDs 7, 8, and 9 become `bottom`
- IDs 10, 11, 12, and 13 become `dress`

The original detailed category is still kept in the metadata, so mapping it to
a simpler app category does not throw that information away.

Before sending thousands of records into Qdrant, I run the validator:

```bash
python scripts/validate_catalog.py \
  --metadata data/processed/deepfashion2_validation_shop_metadata.json
```

for the really large train metadata i changed this so it still checks every
record and id, but only fully opens a repeatable sample of 1000 images by
default. opening all 312k crops one at a time was taking around two days on my
machine and wasnt useful for a normal check. i can still use
`--check-all-images` if i actually want the exhaustive version.

This catches missing fields, missing or broken images, unsupported categories,
duplicate IDs, and Qdrant ID collisions. I added it so i can catch the issue in the beginning

to start qdrant

```bash
docker compose up -d
```

Then i tried a five-item ingestion to just test it

```bash
python scripts/batch_ingest.py \
  --metadata data/processed/deepfashion2_validation_shop_metadata.json \
  --limit 5 \
  --reset
```

If that works, remove the limit:

```bash
python scripts/batch_ingest.py \
  --metadata data/processed/deepfashion2_validation_shop_metadata.json \
  --reset
```

`--reset` only deletes and rebuilds the Qdrant collection. It does not delete
the dataset, the crops, or the metadata file. I use it after a small test so
the five test points do not remain mixed into the full rebuild. If I leave it
off, existing points are updated and new points are added.

The first version embedded one image at a time. That worked for a tiny catalog
but would waste a lot of time on a larger dataset, so I changed it to send a
batch of images through CLIP together and then upsert the whole batch into
Qdrant. CLIP is also loaded only once for the entire run.

I also had to deal with Qdrant's ID rules. It accepts integers or UUIDs, but
dataset IDs can be arbitrary strings. Numeric strings are converted to
integers, and other strings are converted to deterministic UUIDs. This means
the same catalog item gets the same Qdrant ID every time the script runs.

Qdrant stores the ID, the 512-number CLIP vector, and the metadata. It does not
store the actual JPEG; the metadata points back to the crop on disk.

How to run the app

Start the API in one terminal:

```bash
source venv/bin/activate
uvicorn src.api:app --reload
```

Start Streamlit in a second terminal:

```bash
source venv/bin/activate
streamlit run frontend/app.py
```

I added `GET /items/count` and the Streamlit status panel because it was hard
to tell whether the backend was actually connected or whether Qdrant contained
anything.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/items/count
```

When someone uploads an image, the API converts it to RGB, creates a normalized
CLIP vector, and asks Qdrant for the nearest catalog vectors using cosine
similarity. The optional category choice filters the catalog before returning
the highest-ranked items.

How I tested whether retrieval was actually working:

At first, the app could return results, but that did not tell me whether those
results were correct. I added evaluate_retrieval.py so there would be
an actual baseline

In the evaluation, a **query** is a consumer photo of a garment. The gallery is
the collection of shop garments it is searched against. DeepFashion2 tells us
which shop garment is the real match through its pair and style IDs.

The evaluator crops the query and gallery garments, embeds them with CLIP, and
compares the query vector directly with every gallery vector in memory. Since
the vectors are normalized, their dot product is cosine similarity. This is
called exact in-memory search because every selected gallery item is checked;
Qdrant's approximate index is not involved.

Run the original baseline with:

```bash
python scripts/evaluate_retrieval.py
```

By default, that uses 100 valid queries and 1,000 gallery items. It saves the
overall Recall@1, Recall@5, and Recall@10 results, each query's rankings, and 20
image grids under `data/processed/`.

Looking at those grids showed that CLIP often understood the general color,
pattern, or clothing type but still missed the exact garment. It also sometimes
ranked a completely different type of clothing above the correct result.

To check how much of the failure was caused by that category confusion, I added:

```bash
python scripts/evaluate_retrieval.py --category-filter
```

This version only compares a query with gallery items from the same detailed
DeepFashion2 category. It is separate from the broader `top`, `bottom`,
`outerwear`, and `dress` mapping assigned to this DeepFashion2 catalog.

These are the results measured on the same 100-query/1,000-gallery subset:

# ALL TRAININGS AND STUFF
First training:
  All categories:
    Recall@1: 17%
    Recall@5: 28%
    Recall@10: 39%
  Same detailed category only:
    Recall@1: 26%
    Recall@5: 62%
    Recall@10: 79%

Recall@5 means that at least one correct shop match appeared in the first five
results. The jump from 28% to 62% showed that category confusion caused a lot
of failures. The category filter helped, but the 26% Recall@1 also showed that
general-purpose CLIP still has trouble recognizing the exact same garment.

This is all i have done for now :salute: its gna be updated the more i work on it. also i think training stats are going to be put here too


# September 30
i added the script that builds the training triplets before downloading
train.zip. it takes a user pic, finds the matching shop pic, then finds a
different shop item from the same clothing category to use as the negative. i
also made the random choices repeatable and tested it with fake metadata so i
know the matching logic works before throwing the full dataset at it.

when train.zip is downloaded i just need to prepare it with `--source all` and
run `python scripts/build_training_triplets.py`. still havent trained the model
yet though, this just gets the examples ready so i can look at them before the
training loop uses them.



# October 4
i added the pytorch dataset loader for the triplets. basically the json file
tells it which 3 image paths belong together, then the loader actually opens
the anchor, positive, and negative and turns all of them into RGB. i made it
keep the ids too so if one training example looks wrong i can trace it back
instead of having no clue where it came from.

i tested it with fake grayscale, transparent, and normal images and they all
came out as RGB like theyre supposed to. this still isnt the training loop yet,
its just the bridge between the triplet json and whatever model i train next.

# October 27
Research on how the math behind weights and the clip model itself works:
The project uses pretrained openai/clip-vit-base-patch32, a CLIP model with a Vision Transformer image encoder. Its image embeddings have 512 dimensions.

A trainable weight is a numerical parameter used in a computation. A simple linear layer is:

$$
\mathbf{y}=W\mathbf{x}+\mathbf{b},
$$

where x is an input vector, W is a weight matrix, b is a bias vector, and y is the output vector. In a layer with 768 inputs and 512 outputs, the weight matrix has 512 x 768 = 393,216 entries plus 512 biases. The actual CLIP model contains many interacting layers and parameters; no single parameter can generally be labeled as the colour weight or the logo weight.

A neural-network model is a function parameterized by weights $\theta$:

$$
\mathbf{e}=f_{\theta}(I),
$$

where $I$ is an image and $\mathbf{e}\in\mathbb{R}^{512}$ is its embedding. The weights $\theta$ determine how visual input turns into a vector.

For the ViT-B/32 image encoder (means Viual Transformer), the image is preprocessed and split into patches (32 by 32 pixels at the usual 224 by 224 input size). Patches are projected into tokens, processed by transformer blocks, and mapped into CLIP's shared embedding space. One key transformer operation is scaled dot-product attention:

$$
\mathrm{Attention}(Q,K,V) =
\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Tensors in pyTorch: A tensor is basically a collection of numbers with a shape. A scalar has no axes, a vector has one, and a matrix has two. Image batches usually have more. For a batch of 32 RGB images, the CLIP-ready tensor commonly has shape:
$$
(32,3,224,224)
$$
That represents 32 images, 3 colour channels, and 224-by-224 pixels. After CLIP, the embedding batch is typically shaped:
$$
(32,512)
$$ 
This is why batching is useful. Instead of asking CLIP to process one image at a time, scripts/batch_ingest.py can process multiple crops together.

How PyTorch compares the embeddings to find how similar they are:
An embedding is a vector, and I want to compare the direction of vectors rather than letting a longer vector automatically dominate.

# L2 normalization

Pytorch divides each embedding by its length:

$$
\hat{\mathbf e}=\frac{\mathbf e}{\lVert\mathbf e\rVert_2}
$$

and then calculates it using:

$$
\lVert\mathbf e\rVert_2=\sqrt{\sum_{j=1}^{512}e_j^2}
$$

and in PyTorch, it would be coded as:

```python
import torch.nn.functional as F
normalized = F.normalize(features, p=2, dim=-1)
```

# Cosine similarity

Finally, to compare multiple normalized embeddings, PyTorch compares the distance (angle) of the two vectors using. cosine similarity using this function:

```math
\mathrm{sim}(\mathbf{a},\mathbf{b}) =
\frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert_2\lVert\mathbf{b}\rVert_2}
```

This function already accounts for length, but normalizing the vectors make the calculation faster during comparisons and would turn it into a simple dot product.
For an entire gallery, I can calculate all the query-to-gallery scores at once:

```math
\mathbf{s}=G\mathbf{q}
```

Here `G` contains one normalized shop vector per row, `q` is the normalized query vector, and `s` contains a similarity score for every shop item.

```python
scores = gallery_embeddings @ query_embedding
best_scores, best_indices = torch.topk(scores, k=5)
```

# How Recall@K works here

DeepFashion2 supplies the answer through its labels. In the evaluation I've described, a query and shop garment match when their `pair_id` and `style` identify the same garment. The script compares the ranked results with those known labels.

I can define the correct shop matches for a query as:

```math
M(q)=\left\{g\mid
\mathrm{pair\_id}(g)=\mathrm{pair\_id}(q)
\land
\mathrm{style}(g)=\mathrm{style}(q)
\right\}
```

Then I check whether at least one correct match is present in the first K results:

$$
h_K(q)=
\begin{cases}
1, & \text{if a correct match is in the top K} \\
0, & \text{otherwise}
\end{cases}
$$

Across all evaluated queries:

$$
\mathrm{Recall@K} =
\frac{1}{N}\sum_{i=1}^{N}h_K(q_i)
$$

# How ill tell clip that a match is bad using Triplet loss
Once I have three images, I'll put all of them through the **same CLIP image encoder**. They need to share weights so their embeddings are directly comparable.

The embeddings are going to be: (Where *a* = Anchor, *p* = positive, *n* = negative)

$$
a=f_{\theta}(A),\qquad p=f_{\theta}(P),\qquad n=f_{\theta}(N)
$$

I want the anchor to be closer to the positive than to the negative, with some extra separation called a margin, which will help the training go along faster at the rate of how large m is going to be:

$$
d(a,p)+m\le d(a,n)
$$

Triplet Loss measures how much the model violates that goal:

$$
L=\max\big(0,d(a,p)-d(a,n)+m\big)
$$

Lets say that the correct item's distance is 0.70, the wrong item's distance is 0.40, and I use a margin of 0.20. Then the loss would be:

$$
L=\max(0,0.70-0.40+0.20)=0.50
$$

In this case the wrong item is closer, and the goal would be to reduce it.


# November 10
i updated the triplet builder so the training and tuning data dont share the
same garment ids. it now picks the garment groups first and keeps each whole
group on only one side, then it chooses the positive and negative images from
inside that side. this matters because seeing the same actual clothing item in
both files would make the tuning results look way better than they really are.

the default split is 90 percent training and 10 percent tuning and it writes
both json files separately. i also added tests that make sure none of the
anchor, positive, or negative garment ids leak across the two files.

# November 17
i finally added the first actual training script. im starting really small
with 64 training triplets and 32 tuning ones because the point right now is to
make sure backprop actually works without destroying my macbook again. the big
vit part of clip stays frozen and only its final visual projection gets
updated. it checks tuning loss before and after, then saves just those changed
projection weights so the checkpoint doesnt need to contain the whole model.

the first run looked frozen before it even got to clip. it turned out some
packages inside my old venv had the mac `dataless` flag because Documents was
being synced by icloud. i made a python 3.11 venv outside Documents instead and
the same imports started working normally. the 8 training and 4 tuning triplet
test changed the projection weights and the tuning loss went from about .1464
to .1433. thats way too small of a test to claim the model is better but it
does prove the backprop and checkpoint pipeline actually runs.

# November 22 - how the backprop math actually works
i wanted to understand what the training script is actually changing instead
of just saying that pytorch magically learns. im not training the entire clip
model yet because that would be way more expensive. the big vision transformer
is frozen and right now im only training its final visual projection.

the frozen vision transformer turns an image into 768 numbers:

$$
\mathbf{h}=g_{\phi}(I)
$$

where $I$ is the image, $g$ is the vision transformer, $\phi$ represents its
frozen weights, and $\mathbf{h}\in\mathbb{R}^{768}$ is the feature vector it
produces. frozen means those $\phi$ weights are used in the forward pass but
backprop is not allowed to change them.

the trainable projection then turns the 768 features into the 512-number
embedding that the rest of HelpMeDress uses:

$$
\mathbf{z}=W\mathbf{h}
$$

the actual projection has no bias and $W$ has shape $512\times768$, so the
number of weights im changing is:

$$
512\times768=393{,}216
$$

after the projection i normalize the result so its length is one:

$$
\mathbf{e}=\frac{\mathbf{z}}{\lVert\mathbf{z}\rVert_2}
$$

this setup is basically transfer learning. clip already knows a lot about
images, and im only changing how its existing features get mixed together into
the final fashion embedding.


for every triplet the same frozen vision model and the same projection matrix
have to process all three images:

$$
\mathbf{a}=f_W(A),\qquad
\mathbf{p}=f_W(P),\qquad
\mathbf{n}=f_W(N)
$$


before backprop i clear the gradients from the previous batch:

```python
optimizer.zero_grad(set_to_none=True)
```

this matters because pytorch adds gradients together by default. after the
forward pass calculates the loss, this is the line that starts
backpropagation:

```python
loss.backward()
```

pytorch remembered the operations from the forward pass. backprop follows
them in reverse and uses the chain rule to calculate how much every trainable
weight contributed to the loss. for one projection weight $W_{ij}$, the value
it calculates is:

$$
\frac{\partial L}{\partial W_{ij}}
$$

the full chain from the loss back to the projection can be written like:

$$
\frac{\partial L}{\partial W}
=
\frac{\partial L}{\partial d}
\frac{\partial d}{\partial\mathbf{e}}
\frac{\partial\mathbf{e}}{\partial\mathbf{z}}
\frac{\partial\mathbf{z}}{\partial W}
$$

a positive gradient means increasing that weight would increase the loss. a
negative gradient means increasing it would decrease the loss. a gradient near
zero means that weight barely affected the current batch.


the easiest version of a weight update would be normal gradient descent:

$$
W_{\mathrm{new}}
=
W_{\mathrm{old}}
-
\eta\frac{\partial L}{\partial W}
$$

$\eta$ is the learning rate, which is currently $0.0001$. the minus sign moves
the weights in the direction that should lower the loss.

the script actually uses AdamW, which keeps a moving average of the recent
gradient direction and size. a simplified AdamW update is:

$$
W_{t+1}
=
W_t
-
\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
-
\eta\lambda W_t
$$

$\hat{m}_t$ tracks the recent gradient direction, $\hat{v}_t$ tracks its
size, $\epsilon$ prevents division by zero, and $\lambda$ is weight decay that
helps stop the weights from becoming extreme. the actual update happens with:

```python
optimizer.step()
```

so one training batch basically does this:

```text
clear old gradients
  -> send the images through clip
  -> calculate the triplet loss
  -> backpropagate the loss
  -> let AdamW update the projection weights
```

my batch size is 4 triplets, but each triplet contains 3 images. that means
clip actually sees:

$$
4\times3=12
$$

images in one forward pass. the smoke test used 64 training triplets, so one
epoch contained:

$$
\frac{64}{4}=16
$$

batches and therefore 16 optimizer updates. an epoch just means one complete
pass through every training triplet selected for that run.

the tuning triplets are different garment identities that the optimizer is
not allowed to learn from. the script calculates their loss before and after
training, but it does not call `loss.backward()` or `optimizer.step()` on them.
this tells me whether the update also helped on clothes the model did not train
on instead of only memorizing the training examples.

before the 64-triplet smoke training, the tuning distances were:

$$
d(\mathbf{a},\mathbf{p})=0.2665,\qquad
d(\mathbf{a},\mathbf{n})=0.3174
$$

so the gap between the negative and positive was:

$$
0.3174-0.2665=0.0509
$$

after training, the distances were:

$$
d(\mathbf{a},\mathbf{p})=0.2934,\qquad
d(\mathbf{a},\mathbf{n})=0.3528
$$

and the new gap was:

$$
0.3528-0.2934=0.0594
$$

both distances increased, but the negative distance increased more. that means
the wrong garment moved farther away relative to the correct garment, which is
why the tuning loss went from:

$$
0.1491\longrightarrow0.1420
$$

the percentage of tuning triplets still breaking the margin rule also went
from:

$$
100\%\longrightarrow87.5\%
$$

finally i measured how far the complete projection matrix moved:

$$
\left\lVert
W_{\mathrm{after}}-W_{\mathrm{before}}
\right\rVert_2
=
0.305007
$$

that proves backprop actually changed the weights, but 64 training triplets and
32 tuning triplets are still way too small to claim the whole retrieval system
is more accurate. i still need to load this checkpoint into the evaluator and
compare Recall@K against the original pretrained clip model on the same held
out validation queries.

# November 22 - checking Recall@K with the trained checkpoint
i updated the retrieval evaluator so it can load the saved projection instead
of always using the original clip projection. it checks that the checkpoint
was made from the same clip model and that the weight shape matches before it
replaces anything. trained runs also get their own output names so i dont
accidentally overwrite the baseline json.

i ran the same category-filtered evaluation with 100 queries and the same 1000
gallery items. the comparison came out as:

```text
                         Recall@1   Recall@5   Recall@10
pretrained clip             26%        62%         79%
trained projection          27%        62%         81%
```

19 queries moved to a better correct rank, 21 moved to a worse rank, and 60
didnt change. the trained checkpoint crossed the useful cutoffs often enough
to gain 1 point at Recall@1 and 2 points at Recall@10, but it didnt improve
every query and Recall@5 stayed the same.

this is a nice sign that the full training and evaluation connection works,
especially because i only trained on 64 triplets, but its still way too small
to call the model improved in general. the next useful experiment is to train
on a bigger repeatable subset and see whether the held-out Recall@K improvement
gets larger and stays consistent instead of disappearing.

# November 24 - checking Recall@K after 1000 training triplets
i started from pretrained clip again and trained the same projection for one
epoch on 1000 triplets with seed 42. the batch size was still 4, so that came
out to 250 updates. i used 200 separate tuning triplets this time and their
loss went from 0.1460 to 0.0652.

i reran the same 100 queries and 1000 shop items with the category filter on.
here are the scores so far by how many triplets each checkpoint trained on:

| Training triplets | Recall@1 | Recall@5 | Recall@10 |
| ---: | ---: | ---: | ---: |
| 0 (pretrained CLIP) | 26% | 62% | 79% |
| 64 | 27% | 62% | 81% |
| 1,000 | 58% | 86% | 95% |

compared with the 64-triplet run, 31 more queries had the right item at rank
one. the first correct match moved up for 60 queries, stayed put for 34,
and moved down for 6. these scores are for this same validation subset, so
ill check a bigger set of queries and shop items before drawing a wider
conclusion.

i saved the new weights in `data/processed/checkpoints/clip_triplet_1000.pt`
and the rankings in
`data/processed/retrieval_evaluation_trained_1000_category_filtered.json`.

# November 29 - trying the same checkpoint on a bigger gallery
i kept the 1000-triplet checkpoint and tested it again on 500 cropped
validation queries and 5000 shop items. that includes the original 100 queries
and 400 more. i compared both versions of clip with the category filter on
and off using the same queries and gallery.

| Training triplets | Category filter | Recall@1 | Recall@5 | Recall@10 |
| ---: | :--- | ---: | ---: | ---: |
| 0 (pretrained CLIP) | Off | 14.8% | 26.2% | 31.4% |
| 1,000 | Off | 22.2% | 36.4% | 45.6% |
| 0 (pretrained CLIP) | On | 22.6% | 43.8% | 53.4% |
| 1,000 | On | 38.8% | 60.8% | 70.4% |

22 queries lost all their correct matches when the category filter was on
because the query and shop labels disagreed. i counted those as misses for
both models so every row is still out of 500 queries.

the gain held on the 400 extra queries too. Recall@5 went from 27.25% to
36% with the filter off, and from 45.25% to 60.75% with it on. the old
86% was from the smaller benchmark. this run tells me how the same weights
did with a larger pool of shop items and more queries.

i saved the per-query rankings in
`data/processed/retrieval_benchmark_500q_5000g/`.

# November 29 - giving the app a bigger shop catalog
i added 500 shop crops from the training split, one per labeled garment.
the selection uses seed 42 so i can build the same catalog again. i kept the
18 validation shop entries already in qdrant, so the fine-tuned app now has
518 items to search.

i tried the same 3 full consumer photos before and after adding the new
items. with 18 items all 3 had an exact match in the top 5 without a category
filter. with 518 items, all 3 exact matches fell out of the unfiltered top 5.
using the known clothing category brought one match back into the top 5.

then i cropped each photo with its deepfashion2 bounding box and uploaded it
again. the two dress photos (both of the same dress) put the correct item at
rank 2 without a filter and rank 1 with the dress filter. the top still missed.
these were just 3 uploads, but im going to try a crop step in the app since
the two dress photos worked better when i framed the garment.

# November 29 - training on 2000 triplets
i started from pretrained clip again with the same seed, margin, learning
rate, and batch size. the run includes the original 1000 triplets and 1000
more. icloud stalled on some of the planned crops, so i swapped 160 incomplete
triplets for complete ones that were already local. the exact selection is
saved in `data/processed/deepfashion2_train_triplets_2000_local.json`.

one epoch now gives me 500 weight updates. on the same 200 tuning triplets,
loss went from 0.1460 before training to 0.0477 after. the 1000-triplet run
finished at 0.0652 on those same tuning examples.

i used the same 500 cropped queries and 5000 shop items as the last benchmark.
the 22 queries whose matches were removed by the category filter still count
as misses in the filtered rows.

| Training triplets | Category filter | Recall@1 | Recall@5 | Recall@10 |
| ---: | :--- | ---: | ---: | ---: |
| 1,000 | Off | 22.2% | 36.4% | 45.6% |
| 2,000 | Off | 24.2% | 44.8% | 54.8% |
| 1,000 | On | 38.8% | 60.8% | 70.4% |
| 2,000 | On | 44.2% | 68.2% | 77.2% |

with the filter off, 42 more queries found the right garment in the top 5.
the gain showed up in the 400 extra queries from the larger benchmark too.
the new checkpoint is `data/processed/checkpoints/clip_triplet_2000.pt` and
the two `trained_2000` result files are in
`data/processed/retrieval_benchmark_500q_5000g/`.

# November 30 - caching clip features and training on 5000 triplets
i added `--feature-cache data/cache/clip_vision_features.sqlite3` to the
trainer. it saves the 768 numbers the frozen encoder produces for each crop.
every batch still runs the projection, calculates the loss, and updates the
projection weights. the next run can reuse those 768 numbers for every crop
it has already seen.

i checked this by rerunning the full 2000-triplet experiment from the warm
cache. it took 5.9 seconds on cpu, encoded zero images, and reproduced the
original projection weights exactly.

the 5000-triplet run started from pretrained clip and included all 2000
triplets from the previous run plus 3000 more. i kept the same hyperparameters
and 200 tuning triplets. the final tuning loss dropped from 0.0477 to 0.0366.
the cache now holds 14,622 distinct crop features from the train and tuning
samples together.

| Training triplets | Category filter | Recall@1 | Recall@5 | Recall@10 |
| ---: | :--- | ---: | ---: | ---: |
| 2,000 | Off | 24.2% | 44.8% | 54.8% |
| 5,000 | Off | 32.6% | 51.4% | 60.2% |
| 2,000 | On | 44.2% | 68.2% | 77.2% |
| 5,000 | On | 52.6% | 72.2% | 79.4% |

this was the same 500 cropped queries and 5000 shop items. with the filter
off, 33 more queries found the right garment in the top 5. i kept the exact
training selection in `data/processed/deepfashion2_train_triplets_5000_planned.json`,
the weights in `data/processed/checkpoints/clip_triplet_5000.pt`, and the
`trained_5000` results in `data/processed/retrieval_benchmark_500q_5000g/`.

# November 30 - retrying the 10000-triplet run
i stopped the first run when it got stuck reading an icloud placeholder.
i downloaded the selected crops and cached the ones that were already local
in batches. the retry used the default training manifest with seed 42,
including 4704 of the 5000 triplets from the previous experiment. when the
trainer started, it reused 26,049 crop features and encoded 1352 more.

the run did one epoch with the same settings and 200 tuning triplets.
tuning loss finished at 0.0330, down from 0.0366 for the 5000-triplet run.

| Training triplets | Category filter | Recall@1 | Recall@5 | Recall@10 |
| ---: | :--- | ---: | ---: | ---: |
| 5,000 | Off | 32.6% | 51.4% | 60.2% |
| 10,000 | Off | 31.0% | 53.2% | 62.8% |
| 5,000 | On | 52.6% | 72.2% | 79.4% |
| 10,000 | On | 54.4% | 73.4% | 79.6% |

this was the same 500 cropped queries and 5000 shop items. with the filter
off, 9 more queries found an exact match in the top 5, but 8 fewer got it
at rank 1. all three scores went up with the filter on.

the new checkpoint is `data/processed/checkpoints/clip_triplet_10000.pt`.
the two `trained_10000` results are in
`data/processed/retrieval_benchmark_500q_5000g/`.

# November 30 - comparing full uploads to garment crops
i picked 100 photos from the previous 500-query validation pool with seed 42,
using one photo per target garment. i searched the same 5000 shop items twice
for each one, first using the full photo and then the annotated garment crop.
all three checkpoints used the same queries and the category filter was off.

| Training triplets | Query input | Recall@1 | Recall@5 | Recall@10 |
| ---: | :--- | ---: | ---: | ---: |
| 1,000 | Full photo | 12% | 31% | 40% |
| 1,000 | Garment crop | 20% | 42% | 50% |
| 5,000 | Full photo | 23% | 47% | 56% |
| 5,000 | Garment crop | 36% | 60% | 66% |
| 10,000 | Full photo | 19% | 42% | 51% |
| 10,000 | Garment crop | 35% | 58% | 68% |

cropping helped across all three checkpoints. the 5000-triplet checkpoint
had the best Recall@1 and Recall@5 with both inputs. on that checkpoint,
cropping brought 15 new matches into the top five and moved two old hits
out, for a net gain of 13. i used the dataset's bounding boxes here, so
this shows how much a correctly framed crop can help on this sample.

the paired rankings are in
`data/processed/retrieval_full_vs_crop_100q_5000g.json`.

# December 1 - locking the benchmark and planning 20,000 triplets
i saved the exact 500 query crops and 5000 shop crops from the earlier runs in
`data/processed/retrieval_benchmark_500q_5000g/frozen_inputs/development/`.
a query counts as a hit if at least one shop crop in the top k shares its
`pair_id` and positive `style` number. im using the unfiltered score as the
main comparison since the category filter is optional in the app. im keeping
all 500 queries in the filtered score too, even when the filter removes their
correct matches.

i also saved another 500 queries and 5000 shop crops under
`frozen_inputs/reserved/`. they use different validation image ids and pair
ids from the first set, so i can save them for a final check. training and
tuning still use crops from the official training split.

the new training list is `data/processed/deepfashion2_train_triplets_20000_planned.json`.
it includes every triplet from the 5000 and 10000 runs, then fills the rest
from the remaining training examples with seed 42. im keeping one epoch and
the same 200 tuning triplets so i can see what the larger sample does.

icloud had offloaded 19,300 of the crops in the plan. i requested those
files and cached the frozen clip features as the crops came in. when the
trainer started, all 50,138 distinct train and tuning crops already had
features saved. tuning loss went from 0.1460 before training to 0.0241
after, down from 0.0330 at the end of the 10000 run.

| Training triplets | Category filter | Recall@1 | Recall@5 | Recall@10 |
| ---: | :--- | ---: | ---: | ---: |
| 0 (pretrained CLIP) | Off | 14.8% | 26.2% | 31.4% |
| 5,000 | Off | 32.6% | 51.4% | 60.2% |
| 10,000 | Off | 31.0% | 53.2% | 62.8% |
| 20,000 | Off | 35.2% | 53.8% | 62.0% |
| 20,000 | On | 54.4% | 73.6% | 80.4% |

the locked benchmark reproduced the earlier scores. with the category
filter off, the new model got 21 more queries right at rank 1 and 3 more
in the top 5 than the 10000 run. on the 100-photo full vs crop subset,
it got 60% Recall@5 for crops and 40% for full photos. the
5000 checkpoint got 60% and 47% on those same photos, so im keeping it
as the demo checkpoint for now.

the new weights are in `data/processed/checkpoints/clip_triplet_20000.pt`.
i saved the 500-query rankings as `trained_20000` results in the benchmark
folder and the smaller comparison as
`data/processed/retrieval_full_vs_crop_100q_5000g_trained_20000.json`.

# December 1 - trying a 256-dimensional ViT-B/16 from scratch
i added `--model vit-b16-scratch` to the triplet trainer. this model starts
from random weights. it splits each resized image into 16 x 16 pixel patches
and uses the transformer's summary token to make a 256-number embedding.
triplet loss now updates the backbone and the projection together. that
means the image features change every time the weights change, so this run
has to encode the images again as it trains.

i first ran 64 triplets on cpu to make sure it could train and save a
checkpoint. the patch weights and the projection both changed. i then used
the same trainer for a 1000-triplet pilot on the mac gpu.

```bash
python scripts/train_clip_triplet.py --model vit-b16-scratch --device mps \
  --train-triplets data/processed/deepfashion2_train_triplets_20000_planned.json \
  --train-limit 1000 --tuning-limit 200 \
  --output data/processed/checkpoints/vit_b16_triplet_1000.pt
```

the model trained and reloaded, but this first recipe grouped the images too
closely. on the same 200 tuning triplets, the mean cosine distance was 0.0497
for the matching photos and 0.0499 for the wrong ones. tuning loss went up
from 0.1765 to 0.1998.

i ran `evaluate_retrieval.py --model vit-b16-scratch` with the new checkpoint
on the locked 500 queries and 5000 shop crops with the filter off.

| Model | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Pretrained CLIP | 14.8% | 26.2% | 31.4% |
| ViT-B/16 from scratch, 1,000 triplets | 2.2% | 3.6% | 5.8% |

the checkpoint and `vit_b16_scratch_1000_all_categories.json` are saved as
the baseline for the scratch runs. i want to fix how the embeddings learn to
separate the right and wrong items before spending time on a larger run.

# December 1 - checking the starting weights and trying smaller updates
i added `--untrained-seed 42` to the ViT evaluation so i could measure how
it ranks garments before training. i checked that those weights are exactly
the ones the trainer starts with. i also ran the same 1000 triplets and one
epoch again, this time with `--learning-rate 1e-5` instead of `1e-4`. both
runs started with a tuning loss of 0.1765 on the same 200 tuning triplets.

| ViT-B/16 run | Tuning loss | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Untrained, seed 42 | 0.1765 | 1.2% | 3.4% | 5.8% |
| 1000 triplets, learning rate `1e-4` | 0.1998 | 2.2% | 3.6% | 5.8% |
| 1000 triplets, learning rate `1e-5` | 0.1254 | 0.6% | 2.2% | 3.4% |

all three rows used the same 500 queries and 5000 shop crops with the filter
off. the first run moved one more query into the top five overall, from 17
hits to 18. the smaller steps helped the loss on individual tuning triplets,
but that model only got 11 top-five hits against the full shop gallery.
im treating both as pilot runs and using retrieval scores to judge whether
the next training recipe is ready to scale.

the new checkpoint is `data/processed/checkpoints/vit_b16_triplet_1000_lr_1e-5.pt`.
both reports are in `data/processed/retrieval_benchmark_500q_5000g/`, with
`untrained_seed_42` and `1000_lr_1e-5` in their filenames.

# December 1 - looking for harder negatives within each batch
the smaller steps made the loss look better on the prepared triplets, but
the ranking was worse. i tried `--negative-mining in-batch` to give each
query a few other shop crops to compete against while it trains. each anchor
keeps its original positive and picks the most similar shop crop from the
batch that has the same category and a different `item_group_id`. the
original negative is in the pool, so an anchor can still use it if its the
closest choice or there isnt another eligible crop.

im using the same 1000 training triplets, seed 42, batch size 4, margin 0.2,
learning rate `1e-5`, and one epoch. i kept the same 200 fixed tuning triplets
so i can compare tuning loss directly with the earlier runs.

```bash
python scripts/train_clip_triplet.py --model vit-b16-scratch --device mps \
  --train-triplets data/processed/deepfashion2_train_triplets_20000_planned.json \
  --train-limit 1000 --tuning-limit 200 --batch-size 4 --seed 42 --epochs 1 \
  --learning-rate 1e-5 --negative-mining in-batch --log-every 25 \
  --output data/processed/checkpoints/vit_b16_triplet_1000_in_batch_lr_1e-5.pt
```

out of 1000 anchors, 322 had another eligible shop crop in the batch. the
model picked a closer negative for 236 anchors. tuning loss went from
0.1254 with fixed negatives to 0.1229 with in-batch negatives.

| ViT-B/16 run | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Untrained, seed 42 | 1.2% | 3.4% | 5.8% |
| Fixed negatives, 1000 triplets at `1e-5` | 0.6% | 2.2% | 3.4% |
| In-batch negatives, 1000 triplets at `1e-5` | 1.2% | 2.2% | 4.4% |

this used the locked 500 queries and 5000 shop crops with the filter off.
the hardest negatives helped at ranks 1 and 10, but the top 5 still had
11 hits, compared with 17 before training. the per-query results are in
`data/processed/retrieval_benchmark_500q_5000g/vit_b16_scratch_1000_in_batch_lr_1e-5_all_categories.json`.

# December 2 - putting more same-category garments in each batch
the last experiment only gave 322 anchors another eligible negative. i added
`--batch-by-category` to shuffle triplets into same-category batches first.
the leftovers share mixed batches so every example still gets used. this made
244 of the 250 batches single-category and gave 994 of the 1000 anchors at
least one other eligible shop crop.

this is the same 1000 train triplets, seed, learning rate, batch size, margin,
and in-batch miner as before. i added `--batch-by-category` to the training
command above and saved it as
`data/processed/checkpoints/vit_b16_triplet_1000_category_batches_lr_1e-5.pt`.

the miner picked a different negative for 843 anchors. the fixed tuning
loss went up to 0.1935, and even the wrong garments were close to the anchors
on average. retrieval improved on the same 500 queries and 5000 shop crops.

| ViT-B/16 run | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Untrained, seed 42 | 1.2% | 3.4% | 5.8% |
| In-batch mining, shuffled batches | 1.2% | 2.2% | 4.4% |
| In-batch mining, grouped batches | 1.6% | 4.4% | 7.0% |

the top five went from 11 to 22 hits, compared with 17 before training. i
saved the rankings in `data/processed/retrieval_benchmark_500q_5000g/vit_b16_scratch_1000_category_batches_lr_1e-5_all_categories.json`.

# December 23 - trying semi-hard negative mining
the grouped batches gave the miner a lot more choices, and the embeddings
ended up really close together. i added `--negative-mining semi-hard` to
select the closest eligible negative that is farther away than the positive.
with cosine distance and a margin of 0.2, a semi-hard negative falls in this
range:

$$
d(a,p) < d(a,n) < d(a,p)+0.2
$$

if the closest farther negative is outside the margin, its loss is zero. if
all eligible negatives are closer than the positive, i pick the farthest one
to use the least difficult negative available. the trainer reports how many
negatives were semi-hard, hard fallbacks, and easy fallbacks.

this run uses the same 1000 triplets, seed 42, one epoch, learning rate
`1e-5`, grouped batches of 4, and the same tuning and retrieval data.

```bash
python scripts/train_clip_triplet.py --model vit-b16-scratch --device mps \
  --train-triplets data/processed/deepfashion2_train_triplets_20000_planned.json \
  --train-limit 1000 --tuning-limit 200 --batch-size 4 --seed 42 --epochs 1 \
  --learning-rate 1e-5 --negative-mining semi-hard --batch-by-category \
  --output data/processed/checkpoints/vit_b16_triplet_1000_semi_hard_lr_1e-5.pt
```

690 negatives ended up in the semi-hard range, 45 were hard fallbacks and
265 were easy fallbacks. the embeddings spread out more on the 200 fixed
tuning triplets. the average gap between negative and positive distance went
from 0.0065 in the grouped hard-negative run to 0.3886 in the semi-hard run.
tuning loss went up from 0.1935 to 0.2375.

| ViT-B/16 run | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Untrained, seed 42 | 1.2% | 3.4% | 5.8% |
| Grouped hard negatives | 1.6% | 4.4% | 7.0% |
| Grouped semi-hard negatives | 0.6% | 2.2% | 3.8% |

the wider distance gap on the tuning triplets came with fewer exact matches
in the locked 500-query benchmark. top-five hits dropped from 22 to 11.
results are in `data/processed/retrieval_benchmark_500q_5000g/vit_b16_scratch_1000_semi_hard_lr_1e-5_all_categories.json`.

# December 24 - doubling the grouped hard-negative run to 2000 triplets
i went back to the grouped hard-negative recipe because it got 22 top-five
hits in the earlier pilot. i kept the exact 1000 triplets we used then and
sampled 1000 more from the remaining 19000 entries in the planned training
list with `random.Random(42).sample`. i sorted the combined source indexes
and saved those rows as `data/processed/deepfashion2_train_triplets_2000_vit_nested.json`.

the resulting 2000 triplets have 2000 distinct anchor crops. i checked that
their garment identities are separate from the 200 tuning triplets. one epoch
at batch size 4 now means 500 optimizer updates, up from 250. this experiment
changes both the amount of data and the number of updates.

```bash
python scripts/train_clip_triplet.py --model vit-b16-scratch --device mps \
  --train-triplets data/processed/deepfashion2_train_triplets_2000_vit_nested.json \
  --train-limit 2000 --tuning-limit 200 --batch-size 4 --seed 42 --epochs 1 \
  --margin 0.2 --learning-rate 1e-5 --negative-mining in-batch --batch-by-category \
  --output data/processed/checkpoints/vit_b16_triplet_2000_category_batches_lr_1e-5.pt
```

495 of the 500 batches were single-category. the miner replaced 1734 of the
2000 negatives. the fixed tuning loss went from 0.1765 before this run to
0.1987 after it. all 200 tuning triplets missed the 0.2 margin. the average
distance to the correct garment was 0.0016 and to the wrong one was 0.0029.

| Grouped ViT-B/16 with hard negatives | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| 1,000 triplets | 1.6% | 4.4% | 7.0% |
| 2,000 triplets | 1.6% | 4.4% | 7.2% |

i checked the same 500 queries against the locked 5000 shop crops, filter
off. both runs got 22 queries right in the top five. 16 were hits in both
runs, 6 entered the top five and 6 fell out. the extra data and updates
gave us one more top-ten hit overall. the new rankings are in
`data/processed/retrieval_benchmark_500q_5000g/vit_b16_scratch_2000_category_batches_lr_1e-5_all_categories.json`.

# December 24 - comparing 256 and 512 numbers per garment
i added `--embedding-size 512` to the scratch trainer to try a wider final
projection. both models take the same 768 numbers from ViT-B/16. changing the
projection from 256 rows to 512 adds 196,608 trainable weights. i checked
that seed 42 gives both models the same initial backbone weights and the same
first 256 rows in that projection.

i reused the exact 2000 triplets and 200 tuning examples from the last run,
with grouped batches of four and hard negatives. the new checkpoint records
its output size so the evaluator can load it. older ViT checkpoints use 256.

```bash
python scripts/train_clip_triplet.py --model vit-b16-scratch --device mps \
  --embedding-size 512 \
  --train-triplets data/processed/deepfashion2_train_triplets_2000_vit_nested.json \
  --train-limit 2000 --tuning-limit 200 --batch-size 4 --seed 42 --epochs 1 \
  --margin 0.2 --learning-rate 1e-5 --negative-mining in-batch --batch-by-category \
  --output data/processed/checkpoints/vit_b16_triplet_2000_category_batches_512d_lr_1e-5.pt
```

i evaluated the new checkpoint and its seed-42 starting weights on the same
500 queries and 5000 shop crops, with the category filter off. for the
starting weights i used `--untrained-seed 42 --embedding-size 512` with
`--model vit-b16-scratch`. the evaluator reads the size from a trained checkpoint.

| ViT-B/16 | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| 256 dimensions, untrained | 1.2% | 3.4% | 5.8% |
| 512 dimensions, untrained | 1.2% | 3.2% | 5.6% |
| 256 dimensions, 2000 triplets | 1.6% | 4.4% | 7.2% |
| 512 dimensions, 2000 triplets | 1.6% | 4.8% | 6.6% |

the 512-dimensional model got 24 top-five hits after training, up from 16
at initialization. comparing the two trained models, 16 queries hit in both,
8 gained a match with 512 and 6 lost one. that's two extra top-five hits
and three fewer top-ten hits with this seed. all 200 tuning triplets still
missed the 0.2 margin at both widths. im keeping 256 as the default since
512 uses twice the vector storage for a small change in the rankings.

the two new reports are in `data/processed/retrieval_benchmark_500q_5000g/`
with `2000_category_batches_512d` and `untrained_512d_seed_42` in their names.

# December 24 - averaging the patches

i went back to 256 dimensions. what bothered me was how close the right
and wrong garments ended up after training. i wanted to see if the way i
summarized the photo made a difference.

the ViT splits a 224 x 224 crop into 196 patches. up until now i used the
one token that learns to summarize the whole photo (CLS). with
`--pooling mean` i average the 196 patch vectors after the transformer
and pass that average through the same 256-dimensional projection.

i used the same starting weights, triplets and batches as the 256 run above.

```bash
python scripts/train_clip_triplet.py \
  --model vit-b16-scratch --device mps --embedding-size 256 --pooling mean \
  --train-triplets data/processed/deepfashion2_train_triplets_2000_vit_nested.json \
  --train-limit 2000 --tuning-limit 200 --batch-size 4 --seed 42 --epochs 1 \
  --margin 0.2 --learning-rate 1e-5 --negative-mining in-batch --batch-by-category \
  --log-every 50 --output data/processed/checkpoints/vit_b16_triplet_2000_mean_category_batches_lr_1e-5.pt
```

i checked both versions before and after training on the same 500 searches
against 5000 shop crops with the category filter off. the evaluator reads
the pooling choice from the checkpoint. for the starting weights i used
`--untrained-seed 42 --embedding-size 256 --pooling mean`.

| 256 dimensions | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| CLS, untrained | 1.2% | 3.4% | 5.8% |
| CLS, 2000 triplets | 1.6% | 4.4% | 7.2% |
| mean, untrained | 1.2% | 3.0% | 5.2% |
| mean, 2000 triplets | 2.2% | 5.0% | 6.8% |

training with mean pooling took me from 15 to 25 top-five hits with this seed.
going from CLS to mean after training, 18 searches got a top-five match
with both, 7 gained one and 4 lost one. that's 25 hits vs 22. i also lost
two top-ten hits, so im keeping CLS as the default for now.

on the 200 tuning triplets the wrong item was only 0.00045 farther away on
average with mean pooling. all 200 still missed the 0.2 margin. a correct
item can still rank first even if it only beats the wrong one by a tiny bit.

# December 28 - did i just get lucky with the starting weights?

mean pooling got 3 extra top-five hits last time. i wanted to see if that
still happened when i started the model over. changing `--seed` also changes
which 200 triplets i tune on and how i group the batches, so i added
`--init-seed` to change just the starting weights.

i kept `--seed 42` and the same 2000 triplets. i checked that CLS and mean
started with identical weights for each seed, and that all the runs used
the same 500 batches in the same order. the model still gets to pick a
different wrong garment from each batch as it learns.

to repeat it, use the training command above with `--pooling cls` and
`--pooling mean` for each of `--init-seed 43` and `--init-seed 44`. give
each run its own `--output`. i saved both seeds in the new checkpoints.
for the before scores i used `--untrained-seed` with the starting weight
seed and the same pooling choice.

these are top-five hits out of the same 500 development searches against
5000 shop crops, with the category filter off. each search counts once if
any of the first five results has the right `pair_id` and `style`.

| starting seed | CLS before | CLS after | mean before | mean after | mean after minus CLS after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 17 | 22 | 15 | 25 | +3 |
| 43 | 21 | 22 | 17 | 24 | +2 |
| 44 | 17 | 23 | 21 | 25 | +2 |

the funny thing about seed 43 is CLS already got 21 right before training.
after 500 updates it got 22. mean went from 17 to 24. i checked the actual
searches too. 10 gained a match going from trained CLS to trained mean and
8 lost one, which is how i ended up with only 2 extra hits.

mean came out ahead on Recall@5 all three times. averaged across the runs
thats 4.93% vs 4.47% for CLS. these are the same 500 searches repeated
three times. on Recall@10 CLS got 36, 34 and 39 hits vs 34, 37 and 37 for
mean. im keeping mean as the one to compare against for the next top-five
experiment. all six trained models still missed the 0.2 margin on every
one of the 200 tuning triplets.

# December 29 - giving the model more shirts to choose from

i used to pick one wrong shop photo for each user photo. now with
`--loss batch-softmax --batch-by-category` i ask the model to put the
right shirt ahead of all the other shirts in the batch. i skip extra photos
of the same garment so i dont teach it to push a real match away.

for each query i divide the cosine scores by 0.1, apply softmax and take
the negative log of the probability assigned to the right photo. if the
model gives all 8 photos the same score, it gives the right one 1/8 too.
the 0.2 margin still lets me compare the same 200 tuning triplets.

i kept the 500 development searches, 5000 shop crops and category filter off.
here's what i used for the first clip run.

```bash
python scripts/train_clip_triplet.py --model clip --device cpu \
  --train-triplets data/processed/deepfashion2_train_triplets_20000_planned.json \
  --train-limit 20000 --tuning-limit 200 --batch-size 64 --seed 42 --epochs 3 \
  --learning-rate 1e-4 --loss batch-softmax --batch-by-category \
  --feature-cache data/cache/clip_vision_features.sqlite3 \
  --output data/processed/checkpoints/clip_softmax_20000_b64_e3.pt
```

| CLIP projection on 20000 triplets | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| previous triplet run | 35.2% | 53.8% | 62.0% |
| batch softmax, 64 per batch, 3 epochs | 49.2% | 68.4% | 74.0% |
| batch softmax, 128 per batch, 6 epochs | 49.0% | 67.6% | 73.8% |

the first one gained 85 top-five matches and lost 12 vs the old checkpoint.
i changed the batch size and number of passes along with the loss for clip
so this measures the full training setup. doubling both kept the number of
updates about the same. tuning loss dropped from 0.0177 to 0.0167 and i
still lost 4 searches in the top five.

for the scratch ViT i could isolate the loss. i reused the seed 42 mean
pooling run above with 2000 triplets, batches of 4 and one epoch. i swapped
`--negative-mining in-batch` for `--loss batch-softmax` and saved it as
`vit_b16_triplet_2000_mean_softmax_seed_42.pt`.

| ViT-B/16 from scratch, 256 dimensions | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| hardest wrong garment in the batch | 2.2% | 5.0% | 6.8% |
| batch softmax | 0.8% | 4.4% | 5.6% |
| batch softmax, `--temperature 0.05` | 0.8% | 4.2% | 5.8% |

i thought i fixed it when the average distance gap on the tuning set went
from 0.00045 to 0.1127. then i checked the searches. 7 gained a match and
10 lost one. the model can get better at beating one wrong shirt and still
get buried under other shirts in the shop.

halving the temperature made the closest wrong items count more. that run
got 21 top-five hits. im keeping the 25-hit triplet run for scratch ViT.

i also tried the 64 per batch clip checkpoint with `--category-filter`.
the evaluator skipped 22 searches where the category removed every right
answer. i fixed that and reran it. now all 500 count and those 22 are misses.

| using the dataset category | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| previous CLIP projection | 54.4% | 73.6% | 80.4% |
| CLIP batch softmax, 64 per batch | 65.2% | 79.6% | 85.6% |

398/500 clears 78% when the category is given. if someone just uploads
a crop and searches the whole gallery its 342/500, still 48 hits short.
these scores are from the development set. i used the corrected report
`clip_softmax_20000_b64_e3_category_filtered_500q.json`.

# December 29 - training the scratch ViT on 5000 triplets

i kept the original 2000 and sampled 3000 more from the 7744 complete
triplets i had locally in the 20000 plan. i used seed 42 and checked all
three garment ids against tuning. the two sets had zero identities in common.

```bash
p=data/processed
python scripts/expand_vit_triplets.py \
  --source "$p/deepfashion2_train_triplets_20000_planned.json" \
  --previous "$p/deepfashion2_train_triplets_2000_vit_nested.json" \
  --tuning "$p/deepfashion2_tuning_triplets.json" --limit 5000 --seed 42 \
  --output "$p/deepfashion2_train_triplets_5000_vit_nested_local.json"
```

the local pool depends on which crops are downloaded. keep that output if
you want the same rows later. i used the december 24 mean pooling command
with this manifest and `--train-limit 5000`. 1250 updates later it got
20 top-five hits. more data and updates alone didnt fix the tiny distances.

next i took the earlier 2000-triplet model and saved its 768 numbers per crop
right before the final layer. now i could train just that layer in bigger
batches. i tried subtracting the average of the 13841 unique training crops
so features common to nearly every garment had less influence on the angle.
the checkpoint saves that average so uploads get the same subtraction.

```bash
python scripts/train_clip_triplet.py --model vit-b16-scratch --device cpu \
  --vit-head-from "$p/checkpoints/vit_b16_triplet_2000_mean_category_batches_lr_1e-5.pt" \
  --feature-cache data/cache/scratch_vit_frozen.sqlite3 --center-features \
  --train-triplets "$p/deepfashion2_train_triplets_5000_vit_nested_local.json" \
  --train-limit 5000 --tuning-limit 200 --batch-size 128 --seed 42 --epochs 10 \
  --learning-rate 0.001 --loss batch-softmax --batch-by-category \
  --output "$p/checkpoints/vit_b16_scratch_2000_centered_head_5000_b128_e10.pt"
```

with the same encoder and batch order i also tried dropping `--center-features`
and adding `--whiten-pairs` to the centered run, each with its own output.
whitening reduces the influence of directions that change a lot between
photos of the same garment. that got 4 more top-ten matches but tied at 5.

i then tried learning the whole 768 to 256 mapping directly from the 5000
user and shop pairs. i looked for features that varied between garments and
stayed consistent across the two photos. i fit the average and the mapping
on training only. on the same 200 tuning queries against 400 shop photos i
tried ridge values 0.1, 0.01 and 0.001. they got 24, 23 and 32 top-five hits
compared to 17 with the centered layer. the ridge keeps tiny variations from
getting amplified too much.

```bash
python scripts/fit_vit_projection.py \
  --checkpoint "$p/checkpoints/vit_b16_triplet_2000_mean_category_batches_lr_1e-5.pt" \
  --train-triplets "$p/deepfashion2_train_triplets_5000_vit_nested_local.json" \
  --feature-cache data/cache/scratch_vit_frozen.sqlite3 --ridge 0.001 \
  --output "$p/checkpoints/vit_b16_scratch_2000_paired_r001_5000_b128_e10.pt"
```

the paired run reused my naming pattern. the fit itself was one matrix
calculation. the b128 and e10 in that filename apply to the earlier gradient
runs. i checked all 198 backbone tensors against the original scratch weights
after training on 2000 triplets. all 198 matched exactly.

| scratch ViT-B/16, unfiltered development searches | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| 2000 triplets, original mean pooling | 2.2% | 5.0% | 6.8% |
| 5000 triplets, whole model | 1.8% | 4.0% | 6.6% |
| frozen encoder, new projection | 1.2% | 4.0% | 7.6% |
| same projection training, centered | 3.4% | 6.8% | 9.6% |
| centered and whitened using pair differences | 2.8% | 6.8% | 10.4% |
| projection fitted from matching views | 3.0% | 8.0% | 12.2% |

i counted a top-five hit once per search if the pair id and positive style
matched. the paired fit gained 24 searches and lost 9 vs the 2000 run. thats
40/500 instead of 25/500. for this comparison every query searched all 5000
shop images. i picked the paired fit for the milestone check on reserved.

```bash
bench=data/processed/retrieval_benchmark_500q_5000g
python scripts/compare_scratch_recall.py \
  "$bench/vit_b16_scratch_2000_mean_category_batches_lr_1e-5_all_categories.json" \
  "$bench/vit_b16_scratch_2000_paired_r001_5000_b128_e10_all_categories.json"
```

i locked the paired model before looking at reserved. i checked the two
splits for overlap and found zero shared image ids and zero shared pair ids.
all 500 searches and 5000 shop crops loaded in both runs.

| frozen scratch ViT-B/16, 256 dimensions | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| reserved, category filter off | 25/500 (5.0%) | 43/500 (8.6%) | 59/500 (11.8%) |

the target is 390/500 for Recall@5. thats 347 more than this run. im using
development for further changes and treating this as a held-out score for
this checkpoint only.

```bash
report="$bench/vit_b16_scratch_5000_paired_r001_reserved_all_categories.json"
python scripts/evaluate_retrieval.py --model vit-b16-scratch \
  --evaluation-dir "$bench/frozen_inputs/reserved" --query-limit 500 \
  --gallery-limit 5000 --grid-count 0 \
  --checkpoint "$p/checkpoints/vit_b16_scratch_2000_paired_r001_5000_b128_e10.pt" \
  --output "$report"
python scripts/compare_scratch_recall.py --inputs "$bench/frozen_inputs/reserved" "$report"
```

checkpoint sha256 `ea59846bb27b3cecb80a1c974169eb3cde81d86b4e0cd591fe7795afe1d06383`

# December 30 - keeping the variation between patches

266 of the 460 searches i missed didnt even have the right category in
the first five. i tried keeping two summaries of the 196 patches. the mean
describes whats there on average and the standard deviation measures how
much it changes across the crop. the projection takes 1536 inputs now and
still outputs 256 numbers. all 198 encoder tensors matched the scratch run.

the first try got one extra hit. then i realized this fit only reads the
user photo and matching shop photo. if the wrong shirt is offline i can
still use the pair. i got 12421 distinct local matches across 6388 garment
identities, with zero identities shared with tuning. the checkpoint stores
the selected row indexes because the locally available files can change.

| development, 500 searches against 5000 shop crops, all categories | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| patch average, 5000 pairs | 3.0% | 8.0% | 12.2% |
| average and spread, 5000 pairs | 2.2% | 8.2% | 13.2% |
| average and spread, 12421 pairs | 3.2% | 9.6% | 14.8% |

the last row gained 25 top-five hits and lost 17 vs the first one. i kept
the ridge at 0.001 and the category filter off. the 8.6% reserved result
above belongs to the previous checkpoint. i left reserved alone this time.

```bash
p=data/processed
b="$p/retrieval_benchmark_500q_5000g"
ckpt="$p/checkpoints/vit_b16_scratch_local_pairs_patchstats_r001.pt"
report="$b/vit_b16_scratch_local_pairs_patchstats_r001_all_categories.json"
python scripts/fit_vit_projection.py \
  --checkpoint "$p/checkpoints/vit_b16_triplet_2000_mean_category_batches_lr_1e-5.pt" \
  --train-triplets "$p/deepfashion2_train_triplets.json" --local-pairs-only \
  --feature-cache data/cache/scratch_vit_frozen.sqlite3 --pooling mean-std \
  --device mps --ridge 0.001 --output "$ckpt"
python scripts/evaluate_retrieval.py --model vit-b16-scratch \
  --evaluation-dir "$b/frozen_inputs/development" --query-limit 500 \
  --gallery-limit 5000 --grid-count 0 --checkpoint "$ckpt" --output "$report"
python scripts/compare_scratch_recall.py \
  "$b/vit_b16_scratch_2000_paired_r001_5000_b128_e10_all_categories.json" "$report"
```

checkpoint sha256 `670676c1e95b80c640d78457f015a096ab48e636e9641b5afd23a215649980c9`

# December 30 - more shop views

i paired all local user and shop views of the same training garment. `--train-metadata data/processed/deepfashion2_train_metadata.json` gave me 43773 matches across 7817 garments.
on the same 500 development searches, Recall@5 went from 48 hits to 53 (10.6%). adding `--balance-garments` got 49.
best run so far is `vit_b16_scratch_all_views_patchstats_r001.pt` with 3.8% at 1 and 16.2% at 10.

# January 1 - shop photos that kept showing up

on the same 500 development searches, `--agreement-power 1.5 --store-reference-users` took Recall@5 from 53 to 56 hits.
with `--calibrate-gallery` i subtracted half the average of each shop crop's 20 closest training-user scores. that got 63 hits (12.6%).
checkpoint `vit_b16_scratch_agreement15_patchstats_r001.pt` got 5.6% at 1 and 19.2% at 10 with calibration on.

`bash scripts/run_demo.sh --vit` uses the scratch model and a separate local shop index.
i stored the adjustment as one extra Qdrant number. the app search matched all 500 development top fives in order.

# January 2 - three views

i averaged the original, a mirror and an 80% center crop for both uploads and shop photos.
with `--three-view --calibrate-gallery` i got 87/500 top-five hits (17.4%) up from 63 (12.6%) on the same 5,000 development shop photos. no category filter.

# January 2 - keeping the shape of the crop

i realized resizing everything to a square hides how long or wide a piece is. i added `--garment-details` to the projection fit so it can learn from the original proportions, colors and edges too.
on the same 500 development searches against 5,000 shop photos i got 116 top-five hits (23.2%), up from 87. fitting the same 43,888 training pairs without the extra details got 86.
