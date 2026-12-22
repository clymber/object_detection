# Weekly meeting minutes - 2026.12.16

Basketball annotation is paused at 58,000 frames. YOLOX Nano’s baseline and fine-tuned F1 scores will guide whether to annotate more, with a progress report due Monday.

## Funding and handover

- No additional project funding was secured, and about two weeks remain. That may leave too little time to annotate another dataset.

## Annotation and shared access

- Dataset version 0.0.23 has 58,000 annotated frames, about 81.8% complete, with about 22,000 frames annotated last week.

- The remaining 18% may be harder to annotate and was estimated to take three or four days, possibly longer.

- The personal DCU Google Drive link was shared, but it cannot grant outside organizations access. Uploading to the shared drive started during the meeting.

## Model evaluation

- The initial plan was to finish annotation before a YOLOv8 F1 evaluation. The dataset already has training, validation, and test splits.

- The existing notebook takes about half an hour to run a previously trained model. Its predictions help check annotation quality when no second reviewer is available.

- A pretrained baseline helps separate what the model already knows about ball detection from gains due to fine-tuning. A hypothetical 75% baseline might need only 500 extra images rather than 12,000 or 40,000.

- YOLOX Nano was reported to run fastest with reasonable accuracy, but app efficiency is unverified. Choosing the model with the best F1 score was suggested.

- The frames come from five similar videos. More frames may add less variety than footage from different courts, scenarios, or clothing colors.

- Training and testing were estimated at two or three days, with report completeness uncertain. Training now also leaves a saved model and benchmark.

## Updates and options after testing

- Only Alizee Leleu has access to both Slack channels. Updates can go in either channel or be copied to both so everyone sees them.

- If F1 is poor, the team may resume basketball annotation; about 21,000 remaining frames were cited. Strong results could free time for tennis ball or racket data.

- Leo is available if app testing or model integration is needed.

## Next Steps

(Stephen Behan) Provide a reference when Chunyu Long applies for a new position.

(Stephen Behan) Update anyone who missed the meeting afterward.

(Chunyu Long) Complete the emailed form and send a copy to Stephen Behan.

(Chunyu Long) Finish uploading the current dataset to the shared drive and message Alizee Leleu as soon as possible.

(Chunyu Long) Train YOLOX Nano on the current annotated data and report baseline and fine-tuned F1 scores, aiming for two or three days.

(Chunyu Long) Share progress, F1 results, and questions as they come up in either Slack channel or both.

(Chunyu Long) Send the usual progress report on Monday, December 21.

(Alizee Leleu) Check the dataset format once the shared-drive upload is available.

(Alizee Leleu) Relay updates between Slack channels if they are posted in only one.

(Johann Issartel) Offer another dataset, such as tennis balls or rackets, if the basketball F1 results are strong.

(Michael Scriney) Share the meeting notes.

## Decisions Made

Basketball annotation is paused pending the YOLOX Nano F1 results.