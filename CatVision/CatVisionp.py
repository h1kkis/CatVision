import argparse
import os
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

def collect_image_paths(input_path: str):
	input_path = Path(input_path)
	if input_path.is_dir():
		exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
		return [p for p in input_path.rglob("*") if p.suffix.lower() in exts]
	elif input_path.is_file():
		return [input_path]
	else:
		return []

def draw_box(image, box, label, color=(0, 200, 255)):
	x1, y1, x2, y2 = [int(v) for v in box]
	cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
	(text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
	y = max(y1 - 10, text_h + 5)
	cv2.rectangle(image, (x1, y - text_h - 6), (x1 + text_w + 6, y + baseline), color, -1)
	cv2.putText(image, label, (x1 + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

def calculate_center(box):
	"""Вычисляет центр бокса"""
	x1, y1, x2, y2 = box
	return ((x1 + x2) / 2, (y1 + y2) / 2)

def calculate_distance(center1, center2):
	"""Вычисляет евклидово расстояние между двумя центрами"""
	return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)

def track_cats(detected_cats, tracked_cats, max_distance=100):
	"""
	Отслеживает котов между кадрами
	detected_cats: список текущих обнаруженных котов [(center, box, conf), ...]
	tracked_cats: словарь {cat_id: {'center': (x, y), 'box': box, 'conf': conf, 'frames_seen': int}}
	max_distance: максимальное расстояние для сопоставления кота
	"""
	new_tracked_cats = {}
	used_detections = set()
	
	# Сначала пытаемся сопоставить существующих котов с новыми детекциями
	for cat_id, tracked_cat in tracked_cats.items():
		best_match_idx = None
		best_distance = float('inf')
		
		for i, (center, box, conf) in enumerate(detected_cats):
			if i in used_detections:
				continue
			
			distance = calculate_distance(tracked_cat['center'], center)
			if distance < max_distance and distance < best_distance:
				best_distance = distance
				best_match_idx = i
		
		if best_match_idx is not None:
			# Найден подходящий кот
			center, box, conf = detected_cats[best_match_idx]
			new_tracked_cats[cat_id] = {
				'center': center,
				'box': box,
				'conf': conf,
				'frames_seen': tracked_cat['frames_seen'] + 1
			}
			used_detections.add(best_match_idx)
		else:
			# Кот не найден в текущем кадре, но сохраняем его на несколько кадров
			if tracked_cat['frames_seen'] < 5:  # Пропускаем до 5 кадров
				new_tracked_cats[cat_id] = tracked_cat
	
	# Добавляем новых котов
	next_cat_id = max(tracked_cats.keys()) + 1 if tracked_cats else 0
	for i, (center, box, conf) in enumerate(detected_cats):
		if i not in used_detections:
			new_tracked_cats[next_cat_id] = {
				'center': center,
				'box': box,
				'conf': conf,
				'frames_seen': 1
			}
			next_cat_id += 1
	
	return new_tracked_cats

def process_video_stream(camera_source, model, conf_threshold):
	"""Обработка видеопотока в реальном времени с трекингом уникальных котов"""
	cap = cv2.VideoCapture(camera_source)
	
	if not cap.isOpened():
		print(f"[ERROR] Не удалось открыть камеру/видео: {camera_source}")
		return
	
	print("[INFO] Нажмите 'q' для выхода, 's' для сохранения кадра")
	print("[INFO] Система трекинга: каждый уникальный кот считается только один раз")
	
	frame_count = 0
	tracked_cats = {}  # Словарь для отслеживания уникальных котов
	unique_cats_count = 0  # Счетчик уникальных котов
	
	while True:
		ret, frame = cap.read()
		if not ret:
			print("[INFO] Конец видеопотока")
			break
		
		frame_count += 1
		
		# Обработка каждого кадра
		results = model.predict(source=frame, conf=conf_threshold, verbose=False)
		r = results[0]
		names = r.names
		boxes = r.boxes
		
		# Собираем текущих обнаруженных котов
		detected_cats = []
		if boxes is not None and boxes.xyxy is not None:
			xyxy = boxes.xyxy.cpu().numpy()
			cls_ids = boxes.cls.cpu().numpy().astype(int)
			confs = boxes.conf.cpu().numpy()
			
			for box, cls_id, conf in zip(xyxy, cls_ids, confs):
				name = names.get(int(cls_id), str(cls_id))
				if name == "cat":
					center = calculate_center(box)
					detected_cats.append((center, box, conf))
		
		# Обновляем трекинг котов
		previous_count = len(tracked_cats)
		tracked_cats = track_cats(detected_cats, tracked_cats)
		new_cats = len(tracked_cats) - previous_count
		unique_cats_count += new_cats
		
		# Отображаем всех отслеживаемых котов с зеленой рамкой
		for cat_id, cat_info in tracked_cats.items():
			box = cat_info['box']
			conf = cat_info['conf']
			frames_seen = cat_info['frames_seen']
			
			# Зеленая рамка для всех котов
			label = f"Cat #{cat_id} ({conf:.2f})"
			draw_box(frame, box, label, color=(0, 220, 0))
			
			# Добавляем информацию о том, сколько кадров видим этого кота
			x1, y1, x2, y2 = [int(v) for v in box]
			cv2.putText(frame, f"Frames: {frames_seen}", 
					   (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
		
		# Добавляем информацию на кадр
		cv2.putText(frame, f"Frame: {frame_count} | Current: {len(detected_cats)} | Unique: {unique_cats_count}", 
				   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
		
		# Отображение кадра
		cv2.imshow("CatVision - Live Detection", frame)
		
		# Обработка клавиш
		key = cv2.waitKey(1) & 0xFF
		if key == ord('q'):
			break
		elif key == ord('s'):
			# Сохранение текущего кадра
			filename = f"captured_frame_{frame_count}_unique_cats_{unique_cats_count}.jpg"
			cv2.imwrite(filename, frame)
			print(f"[INFO] Кадр сохранен: {filename}")
	
	cap.release()
	cv2.destroyAllWindows()
	print(f"[DONE] Обработано кадров: {frame_count}, уникальных кошек: {unique_cats_count}")

def main():
	parser = argparse.ArgumentParser(description="Обнаружение кошек на изображениях и видеопотоке (YOLOv8 COCO).")
	parser.add_argument("--input", "-i", help="Путь к изображению, папке с изображениями или номер камеры (0, 1, 2...)")
	parser.add_argument("--video", "-v", help="Путь к видеофайлу")
	parser.add_argument("--camera", "-c", type=int, default=0, help="Номер камеры для видеопотока (по умолчанию 0)")
	parser.add_argument("--live", "-l", action="store_true", help="Запустить режим видеопотока с камеры")
	parser.add_argument("--out-dir", "-o", default="output_cats", help="Директория для сохранения разметки")
	parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности для детекции")
	parser.add_argument("--model", default="yolov8n.pt", help="Имя/путь модели YOLOv8 (COCO)")
	args = parser.parse_args()

	# Загружаем модель
	model = YOLO(args.model)  # скачает автоматически при первом запуске
	
	# Определяем режим работы
	if args.live:
		# Режим видеопотока с камеры
		print(f"[INFO] Запуск видеопотока с камеры {args.camera}")
		process_video_stream(args.camera, model, args.conf)
	elif args.video:
		# Режим обработки видеофайла
		print(f"[INFO] Обработка видеофайла: {args.video}")
		process_video_stream(args.video, model, args.conf)
	elif args.input:
		# Режим обработки изображений (оригинальная функциональность)
		image_paths = collect_image_paths(args.input)
		if not image_paths:
			print("[INFO] Изображений не найдено.")
			return

		os.makedirs(args.out_dir, exist_ok=True)
		total_images = 0
		total_cats = 0

		for img_path in image_paths:
			img = cv2.imread(str(img_path))
			if img is None:
				print(f"[WARN] Не удалось прочитать: {img_path}")
				continue

			results = model.predict(source=img, conf=args.conf, verbose=False)
			r = results[0]
			names = r.names  # словарь id->имя класса
			boxes = r.boxes

			cat_count = 0
			if boxes is not None and boxes.xyxy is not None:
				xyxy = boxes.xyxy.cpu().numpy()
				cls_ids = boxes.cls.cpu().numpy().astype(int)
				confs = boxes.conf.cpu().numpy()

				for box, cls_id, conf in zip(xyxy, cls_ids, confs):
					name = names.get(int(cls_id), str(cls_id))
					if name == "cat":
						cat_count += 1
						label = f"cat {conf:.2f}"
						draw_box(img, box, label, color=(0, 220, 0))

			out_path = Path(args.out_dir) / (Path(img_path).stem + "_cats.jpg")
			cv2.imwrite(str(out_path), img)
			print(f"[INFO] {img_path} -> найдено кошек: {cat_count} (сохранено: {out_path})")

			total_images += 1
			total_cats += cat_count

		print(f"[DONE] Обработано изображений: {total_images}, всего кошек: {total_cats}")
	else:
		print("[ERROR] Укажите --input, --video или --live для запуска программы")
		parser.print_help()

if __name__ == "__main__":
	main()