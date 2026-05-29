// ================================================================
// Загвараас гарсан алдааг засах map
// Шинэ алдаа олдвол доорх жагсаалтад нэмнэ үү:
//   'буруу үг': 'зөв үг',
// ================================================================
const SPELLING_MAP: Record<string, string> = {
  // Хувцасны нэр
  'цэвэрлэг':         'куртак',
  'хувцас цэвэрлэг':  'куртак',
  'цэвэрлэгийн':      'куртакны',
  'цэвэрлэгт':        'куртакт',

  // Үйл үг
  'хөдөлмөр':         'хөдөлгөөн',
  'хөдөвлөл':         'хөдөлгөөн',
  'хөдөвлөлөөр':      'хөдөлгөөнөөр',
  'хөдөлмөрлөж':      'хөдөлж',
  'хүчирхаялт':       'хүчирхийлэл',
  'хүчирхайлалт':     'хүчирхийлэл',
  'хүчирхайн':        'хүчирхийллийн',
  'барилцалт':        'барилцаан',
  'баривчилж':        'барьж',
  'хүрэвлэж':         'хүрч',
  'хүрэвечилж':       'хүрч',
  'хүрэвлэсэн':       'хүрсэн',

  // Хувцасны нэр (хөл угтастай буруу үгс)
  'хөлөөсөөсөө':      'өмднөөсөө',
  'хөлөөсөөгөө':      'өмдөө',
  'хөлөөсөө':         'өмднөөс нь',
  'хөлөөсний':        'өмдний',
  'хөлөөсөнд':        'өмдөнд',
  'хөлөөс':           'өмд',
  'хөлгийн':          'цамцны',
  'хөлгийд':          'цамцанд',
  'хөлгийг':          'цамцыг',
  'хөлгий':           'цамц',

  // Биеийн хэсэг
  'цохиулд':          'цээжид',
  'цохиулдаа':        'цээжид',
  'хөлөгийг':         'хөлийг',
  'хөлөгт':           'хөлд',
  'хөлдөө':           'хөлд нь',

  // Байрлал
  'хязгад':           'хязгаарт',
  'камерийн':         'камерын',
  'субьект':          'субъект',
  'субьеkт':          'субъект',
  'субьeкт':          'субъект',

  // Итгэлцэл
  'итгэльцэл':        'итгэлцэл',
  'итгэлцлийн':       'итгэлцлийн',
  'итгэлтэй':         'итгэлцэлтэй',

  // Бусад
  'эргэлзэтэй':       'эргэлзээтэй',
  'тодорхоялоо':      'тодорхойлоо',
  'тодорхояс':        'тодорхой бус',
  'тодорхоягүй':      'тодорхойгүй',
  'дүгнэлтийг':       'дүгнэлтийг',
};

export function cleanReportText(text: string): string {
  let t = text;

  // 1. ** markdown тэмдэгт устга
  t = t.replace(/\*\*/g, '');

  // 2. Spelling map ашиглан алдааг зас
  t = applySpellingMap(t);

  // 3. Мөр бүрийг задал, хоосон зайг цэвэрлэ
  const lines = t.split('\n').map(l => l.trim());

  // 4. Давтагдсан мөрүүдийг устга
  const deduped: string[] = [];
  for (const line of lines) {
    if (line === '' && deduped[deduped.length - 1] === '') continue;
    if (line !== '' && line === deduped[deduped.length - 1]) continue;
    deduped.push(line);
  }

  // 5. Мөр дотор давтагдсан өгүүлбэрийг устга
  const cleaned = deduped.map(line => removeDuplicateSentences(line));

  return cleaned.join('\n').trim();
}

// SPELLING_MAP-г текстэд хэрэглэх (том/жижиг үсгийг хоёуланг нь засна)
function applySpellingMap(text: string): string {
  let result = text;
  for (const [wrong, correct] of Object.entries(SPELLING_MAP)) {
    // Том үсгээр эхэлсэн хувилбар
    const capitalized = wrong.charAt(0).toUpperCase() + wrong.slice(1);
    const corrCapitalized = correct.charAt(0).toUpperCase() + correct.slice(1);

    result = result
      .replace(new RegExp(capitalized, 'g'), corrCapitalized)
      .replace(new RegExp(wrong, 'g'), correct);
  }
  return result;
}

// Нэг мөр дотор давтагдсан өгүүлбэрийг устгах
function removeDuplicateSentences(line: string): string {
  const sentences = line.split(/(?<=[.!?])\s+/);
  if (sentences.length <= 1) return line;

  const seen = new Set<string>();
  const unique: string[] = [];
  for (const s of sentences) {
    const key = s.trim().toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(s);
    }
  }
  return unique.join(' ');
}
