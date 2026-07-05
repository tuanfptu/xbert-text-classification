from urllib.parse import urlparse, parse_qs
from contextlib import suppress
import googleapiclient.discovery
import streamlit as st
import requests
import logging
import matplotlib.pyplot as plt
import re
import os

import numpy as np
import pandas as pd
from demo.preprocessing import preprocessing
from demo.loaded_model_and_predict import *
import torch

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] {%(filename)s:%(lineno)d} %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('my_app.log')
    ],
    datefmt='%Y-%m-%d, %H:%M:%S %z'
)

API_SERVICE_NAME = "youtube"
API_VERSION = "v3"
API_KEY = os.getenv("YOUTUBE_API_KEY")
SEARCH_URL = 'https://youtube.googleapis.com/youtube/v3/search?'
LIMIT_PER_PAGE = 5
model, tokenizer = loaded_model()


class YoutubeHandler:
    def parse_video_id_from_link(self, url, ignore_playlist=False):
        query = urlparse(url)
        if query.hostname == 'youtu.be':
            return query.path[1:]
        if query.hostname in {'www.youtube.com', 'youtube.com', 'music.youtube.com'}:
            if not ignore_playlist:
                with suppress(KeyError):
                    return parse_qs(query.query)['list'][0]
            if query.path == '/watch':
                return parse_qs(query.query)['v'][0]
            if query.path[:7] == '/watch/':
                return query.path.split('/')[1]
            if query.path[:7] == '/embed/':
                return query.path.split('/')[2]
            if query.path[:3] == '/v/':
                return query.path.split('/')[2]

    def extract_custom_username(self, youtube_url):
        # Extract the custom username part from the URL
        if youtube_url:
            match = re.search(r"youtube\.com/@([^/]+)", youtube_url)
            return match.group(1) if match else None
        else:
            st.warning("Please enter a valid YouTube URL")

    def get_channel_id_by_custom_url(self, channel_name):
        try:
            youtube = googleapiclient.discovery.build(API_SERVICE_NAME,
                                                      API_VERSION,
                                                      developerKey=API_KEY)

        # Search for the channel
            search_response = youtube.search().list(
                type='channel',
                part='id',
                q=channel_name,
                maxResults=1
            ).execute()

            if 'items' in search_response:
                channel_id = search_response['items'][0]['id']['channelId']
                return channel_id
            else:
                return None
        except Exception as e:
            print(f"Error retrieving channel ID: {e}")
            return None

    def get_channel_id_from_title(self, channel_title):
        youtube = googleapiclient.discovery.build(API_SERVICE_NAME,
                                                  API_VERSION,
                                                  developerKey=API_KEY)
        request = youtube.search().list(
            q=channel_title, type='channel', part='id', maxResults=1)
        response = request.execute()
        return response['items'][0]['id']['channelId']

    def get_comment_from_YT(self, YT_id):
        youtube = googleapiclient.discovery.build(API_SERVICE_NAME,
                                                  API_VERSION,
                                                  developerKey=API_KEY)

        request = youtube.commentThreads().list(part="snippet,replies",
                                                videoId=YT_id,
                                                maxResults=100)
        response = request.execute()

        return response

    def get_total(self, YT_id):
        youtube = googleapiclient.discovery.build(API_SERVICE_NAME,
                                                  API_VERSION,
                                                  developerKey=API_KEY)
        request_total = youtube.channels().list(part="statistics", id=YT_id)
        response = request_total.execute()
        return response

    def highlight_rows(self, row):
        if row['predicted'] == 1:
            return ['background-color: yellow'] * len(row)
        elif row['predicted'] == 2:
            return ['background-color: red'] * len(row)
        return [''] * len(row)

    def get_list_video_ids_from_channel(self, channel_id):
        youtube = googleapiclient.discovery.build(API_SERVICE_NAME,
                                                  API_VERSION,
                                                  developerKey=API_KEY)
        video_ids = []
        next_page_token = None
        while True:
            request = youtube.search().list(
                part='id',
                channelId=channel_id,
                maxResults=50,  # Adjust this if needed
                pageToken=next_page_token,
                type='video'
            )
            response = request.execute()

            video_ids += [item['id']['videoId']
                          for item in response['items'] if 'videoId' in item['id']]

            next_page_token = response.get('nextPageToken')

            if not next_page_token:
                break

        return video_ids

    # Function to classify comments
    def classify_comments(self, comments):

        comments_data = []

        for comment in comments:

            comment_text = comment['snippet']['topLevelComment']['snippet']['textDisplay']
            processed_comment = preprocessing(
                comment_text)
            inputs = tokenizer(processed_comment, return_tensors="pt",
                               padding="max_length", truncation=True, max_length=80)

            with torch.no_grad():
                outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits, dim=-1).numpy().flatten()
            probabilities = np.round(probabilities, 3)

            lbs = ['clean', 'offensive', 'hate']
            d = dict(zip(lbs, probabilities))
            predicted_class = np.argmax(probabilities)

        # Append the processed comment along with the prediction to the list
            comments_data.append([
                comment_text,
                predicted_class,
                d
            ])

    # Create a DataFrame from the processed comments
        all_df = pd.DataFrame(comments_data, columns=[
            'comment', 'predicted', 'probabilities'])

    # Return the DataFrame with the 'predicted' column
        return all_df['predicted']

    # Function to get video information from a video ID
    def get_video_info(self, video_id):

        youtube = googleapiclient.discovery.build(API_SERVICE_NAME,
                                                  API_VERSION,
                                                  developerKey=API_KEY)

        try:
            # Fetch video details
            video_response = youtube.videos().list(
                part='snippet,statistics', id=video_id).execute()

            video_data = video_response['items'][0]
            snippet = video_data['snippet']
            status = video_data['statistics']

            # Use process_videos to get comments and prediction comment on videos
            comments_df = self.process_videos(video_id)

            # Calculate statistics from processed comments
            if not comments_df.empty:
                offensive_count = (comments_df['predicted'] == 1).sum()
                hate_count = (comments_df['predicted'] == 2).sum()
                total_comments = len(comments_df)
                offensive_percentage = round((offensive_count / total_comments) * 100, 2)
                hate_percentage = round((hate_count / total_comments) * 100, 2)
            else:
                offensive_percentage, hate_percentage = 0, 0

            # Prepare data for DataFrame
            data = pd.DataFrame({
                'title': snippet['title'],
                'videoId': video_id,
                'publishedAt': snippet['publishedAt'],
                'viewCount': status['viewCount'],
                'commentCount': status['commentCount'],
                'Offensive_Percentage': f"{offensive_percentage}%",
                'Hate_Percentage': f"{hate_percentage}%"
                }, index=[0])

            logging.info(f'Get video info of {video_id}')

            return comments_df, data
        except Exception as e:
            logging.error(e)

    # Function to generate thumbnail URLs for a list of video IDs
    def generate_thumbnail_urls(self, video_ids):
        base_url = "https://i.ytimg.com/vi/{}/hqdefault.jpg"
        return [base_url.format(str(id)) for id in video_ids]

    # test function
    def get_comments(self, video_id):
        comments = []
        response = self.get_comment_from_YT(video_id)

        if response:
            for item in response['items']:
                comment = item['snippet']['topLevelComment']['snippet']
                comments.append(
                    [comment['authorDisplayName'], comment['textDisplay']])

            # Process and predict
                processed_comment, prediction, probabilities = self.process_and_predict(
                    comment['textDisplay'])
                comments[-1].extend([prediction, probabilities])

                if 'replies' in item:
                    for reply in item['replies']['comments']:
                        reply_comment = reply['snippet']['textDisplay']
                        comments.append(
                            [reply['snippet']['authorDisplayName'], reply_comment])

                    # Process and predict for reply
                        processed_reply, reply_prediction, reply_probabilities = self.process_and_predict(
                            reply_comment)
                        comments[-1].extend([reply_prediction,
                                            reply_probabilities])
        return comments

    def process_and_predict(self, comment):
        processed_comment = preprocessing(comment)
        inputs = tokenizer(processed_comment, return_tensors="pt",
                            padding="max_length", truncation=True, max_length=80)

        with torch.no_grad():
            outputs = model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=-1).numpy().flatten()
        probabilities = np.round(probabilities, 3)

        lbs = ['clean', 'offensive', 'hate']
        d = dict(zip(lbs, probabilities))

        predicted_class = np.argmax(probabilities)
        return processed_comment, predicted_class, d

    def process_videos(self, video_id):
        all_comments = []

        comments = self.get_comments(video_id)
        all_comments.extend(comments)

        df = pd.DataFrame(all_comments, columns=[
                            'author', 'comment', 'predicted', 'probabilities'])
        df['video_id'] = video_id
        logging.info(f"Finish process video : {video_id}")
        # df = df.style.apply(self.highlight_rows, axis=1)

        return df

    def create_pie_chart(self, dataframe):
        category_counts = dataframe['predicted'].value_counts()

    # Calculate percentages
        total_comments = len(dataframe)
        offensive_ratio = round((category_counts.get(1, 0) / total_comments) * 100, 3)
        hate_ratio = round((category_counts.get(2, 0) / total_comments) * 100, 3)
        normal_ratio = round((category_counts.get(0, 0) / total_comments) * 100, 3)

        labels = 'Offensive', 'Hate', 'Normal'
        sizes = [offensive_ratio, hate_ratio, normal_ratio]
        colors = ['gold', 'lightcoral', 'lightskyblue']
        explode = (0.1, 0, 0)  # "explode" the 'Offensive' part

        fig, ax = plt.subplots()
        ax.pie(sizes, explode=explode, labels=labels, colors=colors,
               autopct='%1.1f%%', shadow=True, startangle=140)
        ax.axis('equal')  # Ensure that pie is drawn as a circle

        return fig


# handler = YoutubeHandler()
